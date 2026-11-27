# Arnold

**A multi-task, multi-embodiment muscle transformer policy.**

Arnold is a transformer policy trained to control musculoskeletal models across 14
manipulation and locomotion tasks spanning four embodiments. This site documents how to
install the code, download the released checkpoints, train new policies, evaluate the
released ones, and reproduce figures in the paper.

[:material-file-pdf-box: Paper (PDF)](https://arxiv.org/pdf/2508.18066){ .md-button .md-button--primary }
[:material-chart-box-outline: Final submission figures](paper-figures.md){ .md-button }

![Arnold's 14 tasks, four embodiments, and three-stage training pipeline](figures/figure-1-overview.png)

<div class="grid cards" markdown>

-   :material-download: **[Installation](installation.md)**

    Docker image or conda environment. Under 30 minutes on a modern machine.

-   :material-database: **[Data and checkpoints](data.md)**

    What ships in the repository, and what you need to fetch from Zenodo.

-   :material-dumbbell: **[Training](training.md)**

    BC, PPO, OBC, OBC-PPO, RL fine-tuning and self-distillation.

-   :material-chart-line: **[Evaluation](evaluation.md)**

    Benchmark the released OBC, Arnold and expert policies.

</div>

## What is included

The repository contains **training, evaluation, and analysis code**. The Zenodo release
provides **pretrained checkpoints, expert policies, benchmark results, and analysis inputs**.

## Model checkpoints and benchmark results

The model and benchmark release is available on Zenodo:

[:material-database: Zenodo record 23015391](https://zenodo.org/records/23015391){ .md-button .md-button--primary }

See [Data and checkpoints](data.md) for the release archives and where to extract them.

## Plots and analyses

| Result | Page |
| --- | --- |
| Performance plots, ablation tables, and learning curves | [Replicate plots](replicate-plots.md) |
| Shared vs. task-specific sensorimotor vocabulary | [Vocabulary ablation](vocabulary-ablation.md) |
| Effective action dimensionality and control-subspace comparisons | [CSI analysis](csi-analysis.md) |
| Training inside a constrained action subspace | [CSI-Finetuning](csi-finetuning.md) |
| MT-SAC vs. MT-PPO | [Multi-task RL baselines](mt-baselines.md) |
| Hand smoothness and Baoding dimensionality | [Hand analysis](hand-analysis.md) |
| Human EMG correlations and gait factors | [EMG and gait analysis](emg-analysis.md) |

The plotting scripts write their outputs under `data/figures/`.

## Citation

If you use Arnold in your research, please cite:

> An, B., Chiappa, A. S., Simos, M., Li, C., & Mathis, A. (2026).
> *Arnold: A multi-task, multi-embodiment muscle transformer policy.* arXiv:2508.18066v2.
> [:material-file-document: arXiv](https://arxiv.org/abs/2508.18066v2) ·
> [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2508.18066)

```bibtex
@misc{an2026arnold,
  title         = {Arnold: A multi-task, multi-embodiment muscle transformer policy},
  author        = {An, Boshi and Chiappa, Alberto Silvio and Simos, Merkourios and
                   Li, Chengkun and Mathis, Alexander},
  year          = {2026},
  eprint        = {2508.18066v2},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2508.18066v2}
}
```
