# Dependencies

Use Python 3.11. Preview any recipe with `python train.py denpo --dry-run`
before installing packages.

| Task | Install | Instructions |
| --- | --- | --- |
| Offline demo or custom CPU training | [CPU requirements](requirements-cpu.txt) in a virtual environment | [CPU demo](../TRAINING.md#cpu-demo) |
| GPU training, Skywork scoring and single-device Transformers generation | [`llm_train`](requirements-llm_train.txt) with CUDA 12.6 | [GPU setup](../TRAINING.md#setup) |
| Default GPU generation with vLLM | Add [`llm_vllm`](requirements-llm_vllm.txt) with CUDA 13.0 | [GPU setup](../TRAINING.md#setup) |
| Optional SPPO scoring with PairRM | Add [`llm_pairrm`](requirements-llm_pairrm.txt) on CUDA | [PairRM setup](../algos/baselines.md#optional-sppo-comparison-with-pairrm) |

Use separate Conda environments for GPU tasks on Linux. Training uses
Transformers 5.6.2 and vLLM 0.26.0 uses Transformers 5.14.1. Keep `llm_train`
active and select the other interpreters with the [shell settings](../.env.example).
With `--backend transformers`, generation uses the training environment.

The files pin direct dependencies. Pip resolves transitive dependencies.
Run the [CPU checks](../TRAINING.md#cpu-checks) in the CPU or training
environment. A clean GPU installation and full GPU run remain unverified.
