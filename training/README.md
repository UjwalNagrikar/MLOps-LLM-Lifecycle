# Training

Run `python -m ml_platform.training --help` for CLI options. LoRA is the default; `--qlora` requires a CUDA device, compatible NVIDIA driver, and the optional `qlora` dependency group. Output includes adapter weights under `artifacts/qwen-lora/adapter`; MLflow stores the adapter and registered Transformers model. Seed, dataset counts, base model, sequence length, optimizer rate, epochs, and LoRA parameters are logged with actual Trainer metrics.

The current trainer uses the normalized held-out split for data sanity only; use the independent generation evaluation command after training. Do not run repeated parameter selection on the final held-out set.
