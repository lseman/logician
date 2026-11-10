#!/usr/bin/env node
import { loadHomeEnv } from "./cli/environment.ts";

// Color-sensitive dependencies must load after the environment is ready.
if (!process.env.FORCE_COLOR) process.env.FORCE_COLOR = "3";
loadHomeEnv();

const { main } = await import("./cli/main.ts");
await main();
