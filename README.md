# xWhyL: Causal Interactive Learning

**NeurIPS 2026** · [Paper (arXiv)](https://arxiv.org/abs/2609.26037) · [OpenReview](https://openreview.net/forum?id=nl4FBxtsew) · [BibTeX](#citation)

Nicholas Tagliapietra, Florian Peter Busch, Moritz Willig, Matej Zečević, Lavdim Halilaj, Juergen Luettin, and Kristian Kersting

**Can we learn causal models from explanations?** The chains `X → M → Y` and `X ← M ← Y` imply the same conditional independences. An expert who knows that intervening on `X` changes `Y` can rule out the second chain without naming a single direct edge.

**xWhyL** formalizes how explanations can distinguish causal models that fit the same observations. The paper also studies the *Causal Tug-of-War* between expert beliefs and observational evidence, giving conditions under which the learner can reject an incorrect explanation.

This repository contains the official implementation of **Causal Interactive Learning (CIL)**. CIL first learns a graph from observational data, then refines it over rounds of expert feedback.

## Quick start

From a Bash shell with Python 3.12, clone the repository and install the dependencies.

```bash
git clone https://github.com/NicholasTaglia/xWHyL-Causal-Interactive-Learning-NeurIPS-2026-.git xwhyl
cd xwhyl
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy pandas matplotlib networkx torch tqdm dagma causal-learn gadjid
```

Run a small experiment on a synthetic 10-node graph with linear mechanisms. The simulated expert answers up to three questions per round about whether one variable affects another.

```bash
python scripts/run_batch_experiments.py --single-run \
  --dataset ER1_linear_10 --num-samples 1000 --seed 1 \
  --learner-name dagma_nll --dagma-warm-iter 500 --dagma-max-iter 1000 \
  --n-rounds 2 --k 3 --feedback-mode binary \
  --activation-mode cumulative_acceptance --output-dir results/demo
```

Open `results/demo/seed_1/results.csv` and compare round 0 (observations alone) with rounds 1 and 2 (after feedback). A lower structural Hamming distance (`shd`) means fewer missing, extra, or reversed edges. The `graphs/` subdirectory contains the ground truth, the initial graph, and annotated graphs for each feedback round.

To simulate an imperfect expert, add `--oracle-error-rate 0.2`. Use `--output-dir results/noisy` to keep both runs.

## Experiments

Run all commands from the repository root. The [CIL loop](src/causal_explanatory_learning.py) uses the [expert models](src/expert.py) to turn feedback into [penalties](src/penalties.md) for the structure learner.

### Neuropathic pain

This experiment applies four cluster-level explanations from the [feedback plan](configs/feedback_plan_neuropathic.json) to the [included dataset](src/data/neuropathic_pain/) in one round. The script saves results under `results/`.

```bash
python scripts/run_neuropathic_custom_feedback.py
```

### Synthetic benchmarks and baselines

| Configuration | Experiment | Runs |
| --- | --- | ---: |
| [CIL](configs/general_benchmark.json) | DAGMA-NLL with five expert error rates on linear data | 450 |
| [Baselines](baselines/grid_baselines_general.json) | PC, LGES, NOTEARS, and DAGMA on nonlinear data | 600 |
| [Constrained baselines](baselines/grid_baselines_constraints.json) | PC and LGES with prior edge information on nonlinear data | 300 |

For a direct comparison, match the datasets, sample sizes, and seeds across configurations. The supplied grids use different defaults.

The NOTEARS baseline requires `python -m pip install gcastle`. Use `--dry-run` to preview each grid.

```bash
python scripts/run_batch_experiments.py --grid-config configs/general_benchmark.json --local --dry-run
python baselines/run_batch_baselines.py --grid-config baselines/grid_baselines_general.json --local --dry-run
python baselines/run_batch_baselines.py --grid-config baselines/grid_baselines_constraints.json --local --dry-run
```

Remove `--dry-run` to execute a grid locally. Keep `--local` unless you have configured the `bsub` settings in the JSON file for an LSF cluster.

To summarize a completed grid, replace `TIMESTAMP` with the timestamp printed by the corresponding runner.

```bash
python scripts/aggregate_results.py batch_results/grid_TIMESTAMP
python scripts/aggregate_baseline_results.py batch_results_baselines/baselines_grid_TIMESTAMP
```

The CIL report (`combined_report_per_round.csv`) groups metrics by configuration and round. The baseline report (`combined_report.csv`) groups them by configuration.

## Citation

```bibtex
@inproceedings{tagliapietra2026xwhyl,
  title     = {{xWhyL}: Causal Interactive Learning},
  author    = {Tagliapietra, Nicholas and Busch, Florian Peter and Willig, Moritz and
               Ze{\v{c}}evi{\'c}, Matej and Halilaj, Lavdim and Luettin, Juergen and
               Kersting, Kristian},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=nl4FBxtsew}
}
```

## License

This repository is licensed under the [Apache License 2.0](LICENSE). The bundled GES implementation has its [own license](baselines/lges/ges/LICENSE.txt).
