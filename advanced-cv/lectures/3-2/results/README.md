# results/ — what appears here

The notebook `vlm_architectures.ipynb` only reads these files.

Written by `experiments.py` → `train.py` (the connector benchmark, GPU):
- `runs/<name>.json` — run summary: test/val loss, BLEU-4, visual gaps, connector parameters, image positions, KV cache, prefill (full and LLM only), minutes, config.
- `runs/<name>_steps.csv` — every 10 steps: loss, lr, gradient norms (connector and gates separately, before clipping), ρ = |ΔW|/|W|, norm ratio or tanh α, tanh β (xattn).
- `runs/<name>_eval.csv` — val loss every 200 steps.
- `runs/<name>_samples.json` — generated captions for the first test images and the references.
- `summary.csv` — all `runs/*.json` together with a `group` column (`experiments.py --aggregate`, also after every launch).

Written by the notebook with `RUN_EXPERIMENTS = True` (laptop, a few minutes):
- `nanovlm_token_maps.npz` — nanoVLM-460M-8k: PCA colours of the 1024 SigLIP patches and the 64 projector tokens, groups of the similarity merge 1024 → 64.
- `nanovlm_mask_check.csv` — per image token: how much the last-layer state changes between two questions, causal vs prefix-LM.
- `nanovlm_attention_share.csv`, `nanovlm_attention_maps.npz` — share of answer attention on image / first token / prompt per layer, 8 × 8 maps, captions.
- `xattn_gate_smollm2.json` — gated cross-attention in SmolLM2-360M: exact equality at zero gates, gradients of the first two steps.
- `blip2_config.json` — BLIP-2 (OPT-2.7B) sizes from its `config.json`.
- `encoder_params.json` — vision-encoder parameter counts built from `config.json` on the meta device.
- `processor_tokens.csv` — visual tokens from the Qwen2-VL, Qwen3-VL, InternVL3, LLaVA-NeXT processors vs `token_budget.py`.
- `mrope_check.json` — M-RoPE positions of transformers' `get_rope_index` (Qwen2-VL) vs ours.
- `deepstack_config.json` — `deepstack_visual_indexes` of Qwen3-VL-2B and Qwen3.5-4B.

Benchmark runs (`python experiments.py --list`):
- `connectors`: `projection`, `xattn`, `resampler`, `patch32`, `patch64` — ~16 min.
- `seeds`: `projection_seed{1,2}`, `xattn_seed{1,2}`, `resampler_seed{1,2}` — ~21 min.

In total 11 runs, ~37 GPU-minutes on an RTX 4090 (an estimate, not a measurement). `python experiments.py --gpus 0 --smoke` writes short versions into `results_smoke/` — a code check only.
