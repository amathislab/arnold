# Evaluation

`src/benchmark.py` evaluates the performance of pretrained models, including those trained
with OBC and Arnold, as well as the expert policies.

## Evaluating OBC and Arnold models

Specify the path to the saved model (`.zip` file) and the task to evaluate:

```bash
python src/benchmark.py \
    --load path/to/your/model.zip \
    --task <task_names> \
    --arnold \
    --normalize \
    --num_episodes <number_of_episodes> \
    --deterministic \
    --device <cpu_or_cuda> \
    --render
```

| Flag | Meaning |
| --- | --- |
| `--load` | Path to your trained model checkpoint. |
| `--task` | One or many of the [available tasks](tasks.md). |
| `--arnold` | Use the Arnold environments and vocabulary for Arnold and OBC transformer checkpoints. |
| `--normalize` | Restore the checkpoint's observation normalization. Use for models trained with normalization, including both examples below. |
| `--num_episodes` | How many episodes to run for evaluation. |
| `--deterministic` | Take deterministic actions from the policy. |
| `--device` | `cpu` or `cuda`. |
| `--render` | Optionally render to video. |

!!! warning "Rendering on macOS"
    `--render` requires running `mjpython` instead of `python`.

### Example: an Arnold model

Extract `arnold-benchmark-results.tar.gz` and `kinesis.tar.gz` from the
[data release](data.md) for this example.

```bash
python src/benchmark.py \
    --load data/final_benchmarks/example_checkpoint/rl_model_64670238_steps.zip \
    --task kinesis \
    --arnold \
    --normalize \
    --num_episodes 10 \
    --deterministic \
    --device cpu
```

### Example: an OBC model

```bash
python src/benchmark.py \
    --load data/final_checkpoints/obc/seed_0/rl_model_54974700_steps.zip \
    --task relocate \
    --arnold \
    --normalize \
    --num_episodes 10 \
    --deterministic \
    --device cpu
```

## Evaluating expert policies

For an expert policy, only the task needs to be specified — the checkpoint is resolved from
`data/expert_policies/`:

```bash
python src/benchmark.py \
    --task <task_name> \
    --expert \
    --num_episodes <number_of_episodes> \
    --deterministic \
    --device <cpu_or_cuda>
```

Include the `--expert` flag to indicate you are testing an expert policy, and set
`<task_name>` to one of the [available tasks](tasks.md).

### Example

```bash
python src/benchmark.py \
    --task relocate \
    --expert \
    --num_episodes 10 \
    --deterministic \
    --device cpu \
    --render
```

## Saving results for the plotting scripts

The main performance comparison in [Figure 3](paper-figures.md#figure-3-multi-task-performance)
uses 200 simulated episodes per task per training seed. The commands above run quick
deterministic evaluations. Omit `--deterministic` to sample actions for a paper comparison.

The plotting scripts read benchmark result JSONs from `data/final_benchmarks/` and
`data/final_benchmarks_extra/`. To regenerate them rather than using the released ones, add
`--save_results` and point `--out_dir` at the directory the relevant plot expects — see
[CSI-Finetuning](csi-finetuning.md) and [Multi-task RL baselines](mt-baselines.md) for the per-arm
destinations.
