/**
 * Live smoke test against the real `agy acp` CLI installed locally.
 * Performs initialize -> session/new (model discovery) -> session/close.
 * Sends ZERO prompts and spends ZERO quota.
 */
import { AcpClientManager } from "../src/acp/client.js";
import { discoverModelsFromAgy } from "../src/acp/models.js";
import { resolveConfig } from "../src/config.js";

async function main() {
  const config = resolveConfig({ models: "all", idleTimeout: 0 });
  const client = new AcpClientManager(config);
  try {
    console.log("1. Initializing real `agy acp`...");
    const init = await client.ensureStarted();
    console.log(
      `   Connected to ${init.agentInfo?.name ?? "unknown"} v${init.agentInfo?.version ?? "?"}`,
    );

    console.log("2. Discovering models (zero prompt, zero quota)...");
    const models = await discoverModelsFromAgy(client, process.cwd(), config);
    console.log(`   Discovered ${models.length} base models:`);
    for (const m of models) {
      const variants = m.variants.length > 0 ? ` [${m.variants.join(", ")}]` : "";
      console.log(`   - antigravity/${m.id}${variants} (${m.name})`);
    }

    if (models.length === 0) {
      throw new Error("Expected at least one model from agy acp.");
    }
    console.log("3. Smoke test PASSED!");
  } finally {
    await client.dispose();
  }
}

main().catch((err) => {
  console.error("Smoke test FAILED:", err);
  process.exit(1);
});
