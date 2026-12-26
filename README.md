# VRAM Calculator for LLMs

How much GPU memory does a model need for inference? Weights + KV cache + runtime, and which GPUs it fits.

```bash
npx vram-calculator qwen3-32b --users 10
```

**Online version:** [vramlab.ru/kalkulyator-vram](https://vramlab.ru/kalkulyator-vram/) · **Dataset with 630 ready estimates:** [Hugging Face](https://huggingface.co/datasets/VRAM-Lab/llm-vram-requirements)

## Example

```
$ npx vram-calculator qwen3-32b --users 10
Qwen3-32B · fp16 · ctx 32768 · 10 user(s)

  weights     61.0 GiB
  KV cache    80.0 GiB
  runtime      5.1 GiB
  total      146.1 GiB

Fits:
  2× RTX PRO 5500 Blackwell                    88 %  tight
  2× H100 NVL                                  79 %  fits
  2× RTX PRO 6000 Blackwell Workstation        77 %  fits
  ...
```

## Options

| Option | Values | Default |
|---|---|---|
| `--quant`, `-q` | `fp16` (BF16), `fp8`, `nvfp4`, `int4`, `q4_k_m` | `fp16`; DeepSeek V4: `int4`, the format it is released in |
| `--kv` | `fp16`, `fp8` | `fp16`; `fp8` only if the weights file sets an FP8 KV cache, as vLLM does with `--kv-cache-dtype auto` |
| `--ctx`, `-c` | context length, tokens | `32768` |
| `--users`, `-u` | concurrent users | `1` |
| `--params --layers --kv-heads --head-dim` | your own model | |
| `--json`, `--list` | JSON output, list of models | |

## Formula

All values in GiB.

| Part | How it is counted |
|---|---|
| Weights | all parameters × bytes per weight: BF16 2, FP8 1, INT4/NVFP4 0.5625, Q4_K_M 0.606. MoE: all parameters, not active ones. Real safetensors or GGUF size from Hugging Face where available |
| KV cache | bytes per token × context × users. GQA: 2 × layers × KV heads × head dim × KV bytes. MLA (DeepSeek, Kimi): layers × (kv_lora_rank + rope_head_dim) × KV bytes |
| Runtime (vLLM) | 2 GiB + 5 % of weights, plus 2 GiB on every extra GPU: memory of several cards is not shared |

Occupancy: up to 70 % roomy, up to 85 % fits, up to 90 % tight, above that does not fit.

## As a library

```bash
npm install vram-calculator
```

```js
import { estimate, fits } from "vram-calculator";

const e = estimate({ model: "deepseek-r1", quant: "fp8", ctx: 65536, users: 8 });
console.log(e.total_gb, fits(e.total_gb).slice(0, 3));
```

## Data

| File | What |
|---|---|
| [`data/models.json`](data/models.json) | 25 models: Qwen 3–4, DeepSeek V3/R1/V3.2/V4, Llama 3.x, gpt-oss, Kimi K2 |
| [`data/gpus.json`](data/gpus.json) | 23 accelerators: NVIDIA RTX, L40S, H100/H200, B200/B300, AMD MI300X/MI355X, Huawei Ascend |

Every record has links to its sources: `config.json` and file sizes on Hugging Face, vendor datasheets. Checked on 2026-11-20; DeepSeek V4, Qwen4 and RTX PRO 5000 72 GB / 5500 on 2026-12-24. Found an error? Open an issue.

## На русском

Сколько видеопамяти нужно модели: веса, KV-кэш и служебная память, и на какие видеокарты она влезет. Те же формулы и данные, что в [калькуляторе VRAM Lab](https://vramlab.ru/kalkulyator-vram/). Подбор сервера под модель с ценой и сроком: [vramlab.ru](https://vramlab.ru/).

## License

MIT © [VRAM Lab](https://vramlab.ru)
