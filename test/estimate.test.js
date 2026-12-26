import { test } from "node:test";
import assert from "node:assert/strict";
import { MODELS, GPUS, estimate, fits, occupancy, calculatorUrl, defaultKv, defaultQuant } from "../src/index.js";

test("Qwen3-32B, BF16, 32k context, 10 users ≈ 146 GiB", () => {
  const e = estimate({ model: "qwen3-32b", quant: "fp16", ctx: 32768, users: 10 });
  assert.equal(e.kv_gb, 80);
  assert.equal(Math.round(e.total_gb), 146);
  assert.ok(fits(e.total_gb).some((s) => s.gpu.id === "rtx-pro-6000-server" && s.count === 2 && s.status === "fits"));
});

test("KV is 16-bit by default, FP8 only where the weights file sets it", () => {
  const qwen = MODELS.find((m) => m.id === "qwen3-32b");
  assert.deepEqual(qwen.kv_fp8_formats, ["nvfp4"]);
  assert.equal(estimate({ model: "qwen3-32b", quant: "fp8", ctx: 32768, users: 10 }).kv_gb, 80);
  assert.equal(estimate({ model: "qwen3-32b", quant: "nvfp4", ctx: 32768, users: 10 }).kv_gb, 40);
  assert.equal(estimate({ model: "qwen3-32b", quant: "int4", ctx: 32768, users: 10 }).kv_gb, 80);
  assert.equal(estimate({ model: "qwen3-32b", quant: "fp8", kv: "fp8", ctx: 32768, users: 10 }).kv_gb, 40);
  assert.equal(defaultKv({ params_b: 70, layers: 80, kv_heads: 8, head_dim: 128 }, "fp8"), "fp16");
});

test("runtime base repeats on every card after the first", () => {
  const e = estimate({ model: "qwen3-32b", quant: "fp16", ctx: 32768, users: 10 });
  const two = fits(e.total_gb).find((s) => s.gpu.id === "rtx-pro-6000-server" && s.count === 2);
  assert.equal(two.used_pct, ((e.total_gb + 2) / 192) * 100);
});

test("MLA models use kv_lora_rank, MoE weights count all parameters", () => {
  const m = MODELS.find((x) => x.kv_lora_rank);
  assert.ok(m);
  const e = estimate({ model: m, quant: "fp8", kv: "fp8", ctx: 1, users: 1 });
  assert.equal(e.kv_gb * 2 ** 30, m.layers * (m.kv_lora_rank + m.rope_head_dim));
});

test("occupancy thresholds", () => {
  assert.equal(occupancy(70, 100).status, "roomy");
  assert.equal(occupancy(85, 100).status, "fits");
  assert.equal(occupancy(90, 100).status, "tight");
  assert.equal(occupancy(91, 100).status, "no");
});

test("data is complete and every record has sources", () => {
  assert.ok(MODELS.length >= 20 && GPUS.length >= 20);
  for (const m of MODELS) assert.ok(m.id && m.params_b > 0 && m.layers > 0 && m.sources.length, m.id);
  for (const g of GPUS) assert.ok(g.id && g.vram_gb > 0 && g.sources.length, g.id);
});

test("calculator link carries the same parameters", () => {
  assert.match(calculatorUrl({ model: "qwen3-32b", quant: "int4" }), /q=int4&kv=fp16/);
  assert.equal(calculatorUrl({ model: "qwen3-32b", quant: "fp16", ctx: 32768, users: 10 }), "https://vramlab.ru/kalkulyator-vram/?q=fp16&kv=fp16&ctx=32768&u=10&m=qwen3-32b");
  assert.match(calculatorUrl({ model: { params_b: 70, layers: 80, kv_heads: 8, head_dim: 128 } }), /m=custom&p=70&l=80&h=8&d=128/);
});

test("DeepSeek V4 defaults to its release format, an explicit format wins", () => {
  for (const id of ["deepseek-v4-flash", "deepseek-v4-pro", "deepseek-v4.1-flash"]) assert.equal(defaultQuant(MODELS.find((m) => m.id === id)), "int4", id);
  assert.equal(estimate({ model: "deepseek-v4-flash" }).weights_gb, 166886535336 / 2 ** 30);
  assert.equal(estimate({ model: "deepseek-v4-flash", quant: "fp16" }).weights_gb, (284e9 * 2) / 2 ** 30);
  assert.match(calculatorUrl({ model: "deepseek-v4-flash" }), /q=int4/);
  assert.equal(defaultQuant(MODELS.find((m) => m.id === "qwen3-32b")), "fp16");
});

test("GPU names are unique", () => {
  assert.equal(new Set(GPUS.map((g) => g.name)).size, GPUS.length);
});
