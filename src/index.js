// VRAM estimate for LLM inference: weights + KV cache + runtime overhead.
// Units: all *_gb values are GiB (bytes / 2^30). Datasheet GPU memory ("80 GB" on H100) is also GiB,
// so the units match. Same formulas as the online calculator: https://vramlab.ru/kalkulyator-vram/
import modelData from "../data/models.json" with { type: "json" };
import gpuData from "../data/gpus.json" with { type: "json" };

/** @typedef {"fp16" | "fp8" | "nvfp4" | "int4" | "q4_k_m"} Quant */
/** @typedef {"fp16" | "fp8"} KvQuant */

export const MODELS = modelData.models;
export const GPUS = gpuData.gpus;

const GIB = 2 ** 30;

// Bytes per weight.
// fp16: FP16/BF16, 2 bytes.
// fp8: FP8 E4M3, 1 byte (block scales add ~0.02 %).
// int4: 4 bits + group scales + layers kept in 16 bits (embeddings, lm_head) ≈ 4.5 bits.
// nvfp4: FP4 E2M1 + FP8 scale per 16 values = 4.5 bits (NVIDIA, "Introducing NVFP4").
// q4_k_m: GGUF Q4_K_M ≈ 4.85 bits (llama.cpp tools/quantize/README.md).
// If a model has weights_bytes[quant] (real safetensors or GGUF size on Hugging Face), that value wins.
export const WEIGHT_BYTES = { fp16: 2, fp8: 1, int4: 0.5625, nvfp4: 0.5625, q4_k_m: 0.606 };
export const KV_BYTES = { fp16: 2, fp8: 1 };

// vLLM runtime memory = 2 GiB (CUDA context, PyTorch and sampler buffers) + 5 % of weights
// (prefill activations, CUDA graphs).
export const RUNTIME_BASE_GB = 2;
export const RUNTIME_SHARE_OF_WEIGHTS = 0.05;

// Occupancy thresholds, share of total GPU memory.
export const OCCUPANCY = { roomy: 0.7, fits: 0.85, tight: 0.9 };

const num = (x) => (typeof x === "number" && Number.isFinite(x) && x > 0 ? x : 0);

/** KV cache bytes per token for one sequence. */
export function kvBytesPerToken(model, kvBytes) {
  const fixed = num(model.kv_bytes_per_token);
  if (fixed > 0) return fixed; // published figure for architectures outside the formulas (DeepSeek V3.2/V4)
  const rank = num(model.kv_lora_rank);
  // MLA (DeepSeek V3/R1, Kimi K2): compressed latent vector + RoPE part of the key per layer.
  if (rank > 0) return num(model.layers) * (rank + num(model.rope_head_dim)) * kvBytes;
  // GQA/MHA: K and V (×2) per layer, KV head and head element.
  return 2 * num(model.layers) * num(model.kv_heads) * num(model.head_dim) * kvBytes;
}

/** Weights format used when none is given: the one the model is released in (native_format), else fp16. */
export const defaultQuant = (model) => model?.native_format ?? "fp16";

/**
 * @param {{ model: object | string, quant?: Quant, kv?: KvQuant, ctx?: number, users?: number }} input
 * quant defaults to the format the model is released in (see defaultQuant). kv defaults to fp16; fp8 only if the weights file itself sets an FP8 KV cache (see defaultKv).
 */
export function estimate({ model, quant, kv, ctx = 32768, users = 1 }) {
  const m = typeof model === "string" ? findModel(model) : model;
  if (!m) throw new Error(`Unknown model: ${model}`);
  quant ??= defaultQuant(m);
  const file = num(m.weights_bytes?.[quant]) / GIB;
  const weights_gb = file > 0 ? file : (num(m.params_b) * 1e9 * (WEIGHT_BYTES[quant] ?? WEIGHT_BYTES.fp16)) / GIB;
  const kvType = kv ?? defaultKv(m, quant);
  const kv_gb = (kvBytesPerToken(m, KV_BYTES[kvType] ?? KV_BYTES.fp16) * num(ctx) * num(users)) / GIB;
  const runtime_gb = RUNTIME_BASE_GB + RUNTIME_SHARE_OF_WEIGHTS * weights_gb;
  return { weights_gb, kv_gb, runtime_gb, total_gb: weights_gb + kv_gb + runtime_gb };
}

/** Used share of GPU memory and status: roomy (≤70 %), fits (≤85 %), tight (≤90 %), no. */
export function occupancy(total_gb, vram_total_gb) {
  const vram = num(vram_total_gb);
  if (vram <= 0) return { used_pct: 0, status: "no" };
  const used = num(total_gb) / vram;
  const status = used <= OCCUPANCY.roomy ? "roomy" : used <= OCCUPANCY.fits ? "fits" : used <= OCCUPANCY.tight ? "tight" : "no";
  return { used_pct: used * 100, status };
}

const COUNTS = { desktop: [1, 2, 4], pcie: [1, 2, 4, 8], sxm: [8], npu: [8] };

/**
 * Default KV cache format, as vLLM picks it with --kv-cache-dtype auto: 16-bit, unless the weights file
 * itself sets FP8 for the KV cache (kv_cache_quant_algo in hf_quant_config.json or kv_cache_scheme in
 * quantization_config). Such files are listed in model.kv_fp8_formats.
 */
export const defaultKv = (model, quant) => (model?.kv_fp8_formats?.includes(quant) ? "fp8" : "fp16");

/**
 * GPU setups that fit total_gb, smallest first (fewer cards, then less memory).
 * GPU memory is not shared: the 2 GiB runtime base repeats on every card after the first.
 */
export function fits(total_gb, gpus = GPUS) {
  const out = [];
  for (const gpu of gpus)
    for (const count of COUNTS[gpu.form] ?? [1, 2, 4, 8]) {
      const vram_total_gb = gpu.vram_gb * count;
      const o = occupancy(total_gb + (count - 1) * RUNTIME_BASE_GB, vram_total_gb);
      if (o.status !== "no") out.push({ gpu, count, vram_total_gb, ...o });
    }
  return out.sort((a, b) => a.count - b.count || a.vram_total_gb - b.vram_total_gb);
}

export function findModel(id) {
  const key = String(id).toLowerCase();
  return MODELS.find((m) => m.id === key || m.name.toLowerCase() === key);
}

/** Link to the same estimate in the online calculator. */
export function calculatorUrl({ model, quant, kv, ctx = 32768, users = 1 }) {
  const m = typeof model === "string" ? findModel(model) : model;
  quant ??= defaultQuant(m);
  const p = new URLSearchParams({ q: quant, kv: kv ?? defaultKv(m, quant), ctx: String(ctx), u: String(users) });
  if (m && MODELS.includes(m)) p.set("m", m.id);
  else if (m) Object.entries({ m: "custom", p: m.params_b, l: m.layers, h: m.kv_heads, d: m.head_dim }).forEach(([k, v]) => p.set(k, String(v)));
  return `https://vramlab.ru/kalkulyator-vram/?${p}`;
}
