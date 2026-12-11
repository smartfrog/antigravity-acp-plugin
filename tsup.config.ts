import { defineConfig } from "tsup";

export default defineConfig({
  entry: ["src/index.ts"],
  format: ["esm"],
  target: "node22",
  platform: "node",
  outDir: "dist",
  clean: false,
  sourcemap: true,
  splitting: false,
  bundle: true,
  noExternal: ["@agentclientprotocol/sdk", "zod"],
  external: [
    "effect",
    /^effect\/.*/,
    "@opencode/plugin",
    /^@opencode\/.*/,
  ],
});
