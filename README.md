# xWhyL: Causal Interactive Learning — Companion Code

This repository contains the companion code for the NeurIPS anonymous submission:

**"xWhyL: Causal Interactive Learning"**

## Main Script
- To run a single experiment, use:
  - `causalexplanatorylearning.py`

## Batch Experiments & Results Aggregation
- The `scripts/` directory contains:
  - Batch runner scripts for running multiple experiments
  - Results aggregation scripts for summarizing experiment outputs

## Baselines
- Baseline methods are implemented in the `baselines/` folder.
- To reproduce baseline results, use:
  - `run_batch_baselines.py` with a configuration file (e.g., a JSON config)

