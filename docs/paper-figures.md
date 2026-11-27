# Paper figures

These six images are rendered from the final submission figure PDFs. See the
[paper](https://arxiv.org/pdf/2508.18066) for the methods and [Replicate plots](replicate-plots.md)
for commands that regenerate individual plots from released or locally collected inputs.

## Figure 1 · Tasks and training

[![Arnold's tasks, four embodiments, and three-stage training pipeline](figures/figure-1-overview.png)](figures/figure-1-overview.png)

Arnold learns 14 [tasks](tasks.md) across four models. [Training](training.md) starts with
on-policy behavior cloning (OBC), fine-tunes specialist policies with PPO, then distills the
improved specialists back into one policy.

## Figure 2 · Muscle transformer architecture

[![Transformer architecture and sensorimotor tokenization for the Die reorient task](figures/figure-2-architecture.png)](figures/figure-2-architecture.png)

A compositional sensorimotor vocabulary gives the transformer shared representations for
observations and actuators across tasks. See the [vocabulary ablation](vocabulary-ablation.md).

## Figure 3 · Multi-task performance

[![Radar chart and task-level comparisons for Arnold, expert policies, and multi-task baselines](figures/figure-3-performance.png)](figures/figure-3-performance.png)

The benchmarks compare each policy's fraction of solved time steps with that of the
corresponding single-task expert. See [evaluation](evaluation.md) and the
[performance plots](replicate-plots.md#performance-plots).

## Figure 4 · Learned control strategies

[![Hand smoothness metrics, walking EMG correlations and gait factors, and Baoding joint kinematics](figures/figure-4-control-strategies.png)](figures/figure-4-control-strategies.png)

The analyses cover [hand smoothness and Baoding kinematics](hand-analysis.md) and
[walking muscle activation and gait factors](emg-analysis.md).

## Figure 5 · Transfer to held-out tasks

[![Learning curves for transfer and training from scratch on Pen reorient, Die reorient, Middle reach, and Little reach](figures/figure-5-generalization.png)](figures/figure-5-generalization.png)

Pretraining on ten tasks speeds up learning on four held-out tasks. See the
[transfer learning curves](replicate-plots.md#transfer-vs-from-scratch).

## Figure 6 · Control dimensionality

[![Action-subspace performance, comparisons of muscle synergies, model capacity, and fine-tuning under subspace constraints](figures/figure-6-dimensionality.png)](figures/figure-6-dimensionality.png)

[Control subspace inactivation](csi-analysis.md) measures performance as muscle actions
are restricted to fewer dimensions. [CSI fine-tuning](csi-finetuning.md) tests how policies
adapt to those constraints.
