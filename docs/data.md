# Data and checkpoints

The repository includes environment and expert configurations under `data/env_configs/`
and `data/expert_configs/`. Download the experiment inputs from the
[Zenodo release](https://zenodo.org/records/23015391).

## External inputs

| Zenodo archive | Extracts to | Contents |
| --- | --- | --- |
| `arnold-benchmark-results.tar.gz` | `data/final_benchmarks/` | Per-seed benchmark results, expert references, single-task and transfer logs, and an example Arnold checkpoint. |
| `arnold-benchmark-results-extra.tar.gz` | `data/final_benchmarks_extra/` | CSI evaluations, bilateral and normalization ablations, and cached multi-task RL baseline curves. |
| `analysis.tar.gz` | `data/analysis/` | Cached learning and PCA/NMF curves, analysis selections, hand signals, EMG inputs, gait recordings, and exported tables. |
| `arnold-final-checkpoints.tar.gz` | `data/final_checkpoints/` | Model weights with normalization and config files for evaluation, rollout collection, and resumed training. |
| `expert-policies.tar.gz` | `data/expert_policies/` | Single-task expert checkpoints for training and evaluation. |
| `kinesis.tar.gz` | `data/kinesis/` | MuJoCo model assets for the Walk to point task. |

Run the commands for your downloaded archives from the repository root. The example
assumes the archives are in the current directory.

```bash
mkdir -p data
tar -xzf arnold-benchmark-results.tar.gz -C data
tar -xzf arnold-benchmark-results-extra.tar.gz -C data
tar -xzf expert-policies.tar.gz -C data
tar -xzf analysis.tar.gz -C data
tar -xzf arnold-final-checkpoints.tar.gz -C data
tar -xzf kinesis.tar.gz -C data
```

The single-task and transfer folders contain training logs and configurations, not model
checkpoints. The bundled example checkpoint is
`data/final_benchmarks/example_checkpoint/rl_model_64670238_steps.zip`, accompanied by
`rl_model_vecnormalize_64670238_steps.pkl`. Other checkpoint paths require the separate
model release. Training logs alone cannot generate new rollout recordings.

## Resulting layout

```text
data/
├── env_configs/                    # in Git
├── expert_configs/                 # in Git
├── final_benchmarks/
│   ├── arnold_single_task/          # per-task training logs
│   ├── transfer_learning/           # eight transfer/scratch runs
│   ├── example_training_curve/      # base OBC logs
│   ├── example_checkpoint/          # one model + normalization/configs
│   ├── expert_policies/             # reference JSONs, not expert weights
│   └── <method>/seed_<n>/           # benchmark results
├── final_benchmarks_extra/
│   ├── csi*/                        # CSI evaluation results
│   └── mt-curves/                   # cached MLP baseline curves
├── analysis/
│   ├── reproduction/               # selections and references
│   ├── signals/                    # supplied compact hand recordings
│   ├── emg/                        # human/simulation profiles and gait rollouts
│   ├── historical_curves.csv
│   └── learning_curves.csv.gz
├── final_checkpoints/              # separate download
├── expert_policies/                # separate download: weights
└── kinesis/                        # separate download: model assets
```

Recordings, fresh intervention results and figures are generated under `data/activations/`,
`data/pca_analysis/` and `data/figures/`, respectively.

## Weights & Biases

!!! note "`plot_mt_algos.py` runs offline"
    `plotting/plot_mt_algos.py` reads its MT-SAC / MT-PPO learning curves from the cached
    CSVs in `data/final_benchmarks_extra/mt-curves/` (included in the `final_benchmarks_extra`
    download), so it runs without wandb access.

    Any missing curve is re-fetched from Weights & Biases automatically and re-cached, which
    requires a logged-in `wandb` account with access to the runs referenced in the script.
    External users may not have access to the original wandb runs, and they may eventually
    be deleted by the Arnold team.

## Analysis inputs

`data/analysis/reproduction/` contains selected benchmark filenames, analysis cohorts,
EMG muscle mappings and human reference values. Shared task labels live in
`src/analysis/metadata.py`. Recording axes come from file metadata or the task model. Expert summaries under
`data/final_benchmarks/expert_policies/` provide the reference for relative performance.
Offline hand analyses default to supplied compact recordings in `data/analysis/signals/`.
`collect_activations.py` writes to `data/activations/`; intervention results use
`data/pca_analysis/`. `data/analysis/` holds EMG inputs, exported tables and portable
learning curves. The packaged `data/analysis/learning_curves.csv.gz` and
`data/analysis/historical_curves.csv`
files contain cached plot data, not raw recordings.

Collect/export hand recordings with [Analysis signals](signals.md). Human EMG requires
external preprocessed subject profiles; [EMG analysis](emg-analysis.md) documents their
format and import command.
