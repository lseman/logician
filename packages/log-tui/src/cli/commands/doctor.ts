import {
	buildDoctorReport,
	formatDoctorReport,
} from "@logician/log-runtime/diagnostics";
import {
	formatInstallation,
	inspectInstallation,
} from "../../application/diagnostics/doctor.ts";
export async function runDoctor(args: string[], cwd: string): Promise<void> {
	const base = await buildDoctorReport(cwd);
	const report = {
		...base,
		installation: inspectInstallation(base.configuredTheme),
	};
	process.stdout.write(
		args.includes("--json")
			? `${JSON.stringify(report, null, 2)}\n`
			: `${formatDoctorReport(report)}\n${formatInstallation(report.installation)}\n`,
	);
	process.exitCode =
		report.config.valid &&
		report.workspace.present &&
		report.native.healthy &&
		report.installation.theme.valid
			? 0
			: 1;
}
