#!/usr/bin/env node
import { parseArgs } from "node:util";
import { MODELS, estimate, fits, findModel, calculatorUrl, defaultQuant } from "../src/index.js";

const HELP = `Usage: vram-calculator <model> [options]
       vram-calculator --params 70 --layers 80 --kv-heads 8 --head-dim 128 [options]
       vram-calculator --list

Options:
  -q, --quant   fp16 | fp8 | nvfp4 | int4 | q4_k_m   (default fp16; DeepSeek V4: int4, its release format)
      --kv      fp16 | fp8   KV cache format (default: fp16; fp8 if the weights file sets it)
  -c, --ctx     context length in tokens (default 32768)
  -u, --users   concurrent users (default 1)
      --json    print JSON
      --list    list known models`;

const { values: o, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    quant: { type: "string", short: "q" }, kv: { type: "string" },
    ctx: { type: "string", short: "c", default: "32768" }, users: { type: "string", short: "u", default: "1" },
    params: { type: "string" }, layers: { type: "string" }, "kv-heads": { type: "string" }, "head-dim": { type: "string" },
    json: { type: "boolean" }, list: { type: "boolean" }, help: { type: "boolean", short: "h" },
  },
});

if (o.help || (!positionals.length && !o.params && !o.list)) { console.log(HELP); process.exit(0); }
if (o.list) { for (const m of MODELS) console.log(`${m.id.padEnd(24)} ${m.name} · ${m.params_b}B`); process.exit(0); }

const model = o.params
  ? { id: "custom", name: "Custom model", params_b: +o.params, layers: +o.layers, kv_heads: +o["kv-heads"], head_dim: +o["head-dim"] }
  : findModel(positionals[0]);
if (!model) { console.error(`Unknown model "${positionals[0]}". Run with --list.`); process.exit(1); }

o.quant ??= defaultQuant(model);
const input = { model, quant: o.quant, kv: o.kv, ctx: +o.ctx, users: +o.users };
const e = estimate(input);
const setups = fits(e.total_gb).slice(0, 5);
const url = calculatorUrl(input);

if (o.json) {
  console.log(JSON.stringify({ model: model.id, quant: o.quant, kv: o.kv ?? null, ctx: +o.ctx, users: +o.users, estimate: e, fits: setups.map((s) => ({ gpu: s.gpu.id, count: s.count, used_pct: +s.used_pct.toFixed(1), status: s.status })), url }, null, 2));
} else {
  const f = (x) => x.toFixed(1).padStart(7);
  console.log(`${model.name} · ${o.quant} · ctx ${o.ctx} · ${o.users} user(s)\n`);
  console.log(`  weights  ${f(e.weights_gb)} GiB\n  KV cache ${f(e.kv_gb)} GiB\n  runtime  ${f(e.runtime_gb)} GiB\n  total    ${f(e.total_gb)} GiB\n`);
  console.log(setups.length ? "Fits:" : "Does not fit one node: you need a cluster.");
  for (const s of setups) console.log(`  ${s.count}× ${s.gpu.name.padEnd(40)} ${s.used_pct.toFixed(0).padStart(3)} %  ${s.status}`);
  console.log(`\nOpen in the online calculator: ${url}`);
}
