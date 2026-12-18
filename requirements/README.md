# Dependencies

Follow the [setup instructions](../TRAINING.md#setup) to install two separate
Python 3.11 environments on Linux. Use an NVIDIA driver that supports both
CUDA versions.

| Environment | Responsibilities | PyTorch wheel index |
| --- | --- | --- |
| [`llm_train`](requirements-llm_train.txt) | Runners, reward scoring, log probabilities and training | [CUDA 12.6](https://download.pytorch.org/whl/cu126/torch/) |
| [`llm_vllm`](requirements-llm_vllm.txt) | Generation through [vllm_generate.py](../workers/vllm_generate.py) | [CUDA 13.0](https://download.pytorch.org/whl/cu130/torch/) |

The requirement files pin the direct dependencies and configure the PyTorch
indexes. Pip resolves transitive dependencies. The Skywork recipes run
without TRL or a benchmark judge. Only the optional
[SPPO comparison with PairRM](../algos/baselines.md#optional-sppo-comparison-with-pairrm)
requires a third environment for scoring.

The [CPU checks](../TRAINING.md#cpu-checks) cover code and reported results.
A clean GPU installation and training run remain unverified.
