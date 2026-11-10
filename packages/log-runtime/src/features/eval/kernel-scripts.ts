import { KERNEL_OUTPUT_LIMIT_BYTES } from "./kernel-protocol.ts";

// Python kernel: persistent loop reading JSON code from stdin
export const PYTHON_KERNEL_SCRIPT = `
import sys, os, json, io

os.environ["PYTHONSTARTUP"] = ""

G = {"__name__": "__main__", "__builtins__": __builtins__}

class BoundedOutput(io.StringIO):
    def __init__(self, budget):
        super().__init__()
        self.budget = budget
    def write(self, text):
        if len(text) > ${KERNEL_OUTPUT_LIMIT_BYTES} - self.budget[0]:
            raise RuntimeError("Kernel output limit exceeded (${KERNEL_OUTPUT_LIMIT_BYTES} bytes)")
        size = len(text.encode("utf-8"))
        if self.budget[0] + size > ${KERNEL_OUTPUT_LIMIT_BYTES}:
            raise RuntimeError("Kernel output limit exceeded (${KERNEL_OUTPUT_LIMIT_BYTES} bytes)")
        self.budget[0] += size
        return super().write(text)


def process_request(code, request_id):
    old_stdout, old_stderr = sys.stdout, sys.stderr
    budget = [0]
    stdout, stderr = BoundedOutput(budget), BoundedOutput(budget)
    sys.stdout, sys.stderr = stdout, stderr
    try:
        exec(code, G)
        response = {"id": request_id, "status": "success", "output": stdout.getvalue()}
    except Exception as e:
        response = {"id": request_id, "status": "error", "error": str(e)}
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
    response["stderr"] = stderr.getvalue()
    return json.dumps(response)

while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        rid = req.get("id", "")
        code = req.get("code", "")
        reset = req.get("reset", False)
        if reset:
            for k in list(G.keys()):
                if not k.startswith('_') and k not in {'__name__', '__builtins__'}:
                    del G[k]
            G["__name__"] = "__main__"
        sys.stdout.write(process_request(code, rid) + "\\n")
        sys.stdout.flush()
    except json.JSONDecodeError:
        sys.stdout.write(json.dumps({"id": "", "status": "error", "error": "Invalid JSON"}) + "\\n")
        sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(json.dumps({"id": "", "status": "error", "error": str(e)}) + "\\n")
        sys.stdout.flush()
`;

// JS kernel: persistent eval loop using Bun Web Streams
// This is host execution in a persistent subprocess, not an OS sandbox.
// Convenience shims below limit accidental access; Bun and host I/O remain available.
export const JS_KERNEL_SCRIPT = `
const encoder = new TextEncoder();
const decoder = new TextDecoder();

async function* readLines(stream) {
    let buffer = '';
    for await (const chunk of stream) {
        buffer += decoder.decode(chunk, { stream: true });
        const lines = buffer.split('\\n');
        buffer = lines.pop() || '';
        for (const line of lines) yield line;
    }
    if (buffer) yield buffer;
}

async function processRequest(code, requestId) {
    try {
        const parts = [];
        let outputBytes = 0;
        const appendOutput = text => {
            if (text.length > ${KERNEL_OUTPUT_LIMIT_BYTES} - outputBytes) throw new Error("Kernel output limit exceeded (${KERNEL_OUTPUT_LIMIT_BYTES} bytes)");
            const size = encoder.encode(text).byteLength + (parts.length ? 1 : 0);
            if (outputBytes + size > ${KERNEL_OUTPUT_LIMIT_BYTES}) throw new Error("Kernel output limit exceeded (${KERNEL_OUTPUT_LIMIT_BYTES} bytes)");
            outputBytes += size;
            parts.push(text);
        };
        const orig = { log: console.log, warn: console.warn, err: console.error };
        const capture = (...a) => appendOutput(a.map(x => typeof x === 'object' ? JSON.stringify(x, null, 2) : String(x)).join(' '));
        console.log = capture; console.warn = capture; console.error = capture;

        // Helpers created per-request so print() closes over the parts array via closure.
        const _omp = {
            display(value) {
                if (typeof value === 'object' && value !== null) {
                    return JSON.stringify(value, null, 2);
                }
                return String(value);
            },
            print(...args) {
                appendOutput(args.map(x => typeof x === 'object' ? JSON.stringify(x, null, 2) : String(x)).join(' '));
            },
            read(path) {
                return Bun.file(path).text();
            },
            write(path, content) {
                return Bun.write(path, content);
            },
            completion(prompt, schema) {
                return JSON.stringify({ prompt, schema });
            },
            wait(handles) {
                return JSON.stringify({ handles });
            },
            budget() {
                return JSON.stringify({ elapsed: performance.now(), tokens: 0 });
            },
        };

        // Convenience shims for process/require; these are not an isolation guarantee.
        const savedProcess = globalThis.process;
        const savedRequire = globalThis.require;
        globalThis.process = new Proxy(Object.create(null), { get(_t, p) { return undefined; } });
        globalThis.require = function _nope() { throw new Error('require is not available'); };
        try {
            const AsyncFunction = Object.getPrototypeOf(async function() {}).constructor;
            const fn = new AsyncFunction('process', 'require', '_omp', 'try { ' + code + ' } catch(e) { throw e; }');
            await fn(globalThis.process, globalThis.require, _omp);
            return JSON.stringify({ id: requestId, status: 'success', output: parts.join('\\n') || '' });
        } catch (e) {
            return JSON.stringify({ id: requestId, status: 'error', error: e.message || String(e) });
        } finally {
            globalThis.process = savedProcess;
            globalThis.require = savedRequire;
            console.log = orig.log; console.warn = orig.warn; console.error = orig.err;
        }
    } catch (e) {
        return JSON.stringify({ id: requestId, status: 'error', error: e.message || String(e) });
    }
}

(async () => {
    for await (const line of readLines(process.stdin)) {
        const t = line.trim();
        if (!t) continue;
        try {
            const req = JSON.parse(t);
            const rid = req.id || '';
            const code = req.code || '';
            const reset = req.reset || false;
            if (reset) {
                // Clear global variables but keep builtins
                const keys = Object.keys(globalThis);
                for (const k of keys) {
                    if (!k.startsWith('_') && !Object.hasOwnProperty.call(globalThis, k)) {
                        delete globalThis[k];
                    }
                }
                process.stdout.write(JSON.stringify({ id: rid, status: 'success', output: '// state reset\\n' }) + '\\n');
            } else {
                process.stdout.write(await processRequest(code, rid) + '\\n');
            }
        } catch (e) {
            process.stdout.write(JSON.stringify({ id: '', status: 'error', error: e.message }) + '\\n');
        }
    }
})();
`;
