# Arnold

**A multi-task, multi-embodiment muscle transformer policy**

[**Project site & documentation**](https://cnai.epfl.ch/arnold/) · [**Paper (PDF)**](https://arxiv.org/pdf/2508.18066) · [arXiv](https://arxiv.org/abs/2508.18066) · [**Checkpoints & data**](https://zenodo.org/records/23015391)

Arnold controls four simulated musculoskeletal embodiments across **14 tasks** in reaching, dexterous manipulation, and locomotion. A shared sensorimotor vocabulary lets one transformer handle different observations and muscle actions. Training combines on-policy behavior cloning, single-task reinforcement learning, and self-distillation.

![Figure 1. Arnold's tasks, four embodiments, and three-stage training pipeline](docs/figures/figure-1-overview.png)

## Results

Arnold averaged **104.7% of single-task expert performance** across the 14-task benchmark. Relative performance divides each policy's fraction of solved time steps by the corresponding expert's fraction.

[![Figure 3. Radar chart and per-task comparisons of Arnold, multi-task baselines, and single-task experts](docs/figures/figure-3-performance.png)](docs/figures/figure-3-performance.png)

[View all six submission figures](docs/paper-figures.md) · [Reproduce the plots and analyses](https://cnai.epfl.ch/arnold/replicate-plots/)

## Get started

[Install with Docker or Conda](https://cnai.epfl.ch/arnold/installation/) · [Set up data and checkpoints](https://cnai.epfl.ch/arnold/data/) · [Train](https://cnai.epfl.ch/arnold/training/) · [Evaluate](https://cnai.epfl.ch/arnold/evaluation/)

[Citation and BibTeX](docs/index.md#citation) · [BSD 3-Clause license and third-party notices](LICENSE)
