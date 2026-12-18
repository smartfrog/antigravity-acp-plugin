#!/usr/bin/env node
/**
 * Executable wrapper for fake-agy.ts so AcpClientManager can spawn it directly
 * with `acp` as the first argument, just like the real `agy` CLI binary.
 */
import { spawn } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const tsxBin = resolve(here, "../../node_modules/.bin/tsx");
const target = resolve(here, "fake-agy.ts");

const child = spawn(tsxBin, [target, ...process.argv.slice(2)], { stdio: "inherit" });
child.on("exit", (code) => process.exit(code ?? 0));
