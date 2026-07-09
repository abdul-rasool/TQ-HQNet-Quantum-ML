# TQ-HQNet Complete Code

This folder contains the runnable code and final result assets for:

**TQ-HQNet: A Trainability-Aware and Qubit-Efficient Hybrid Quantum Neural Network for Cross-Domain Learning on Heterogeneous Data**

## What This Project Does

TQ-HQNet is a hybrid quantum-classical learning framework designed for cross-domain binary classification under strict qubit budgets. The project studies whether trainability-aware circuit selection and multi-expert quantum fusion can improve over a fixed hybrid quantum baseline across heterogeneous domains.

The final benchmark covers four domains:

- `Parkinsons`: neurological disorder diagnosis from voice features
- `PhishingWebsites`: phishing detection from handcrafted website features
- `AAPLDirection`: financial direction prediction from stock indicators
- `ArxivAIvsNE`: scientific-document classification using a binary subset of arXiv papers (`cs.AI` vs `cs.NE`)

## Folder Structure

- `src/`: all source code for data loading, preprocessing, model training, search, ablations, and figure generation
- `results/`: saved metrics, selected configurations, and paper-ready result figures
- `requirements.txt`: Python dependencies for reproducing the project

## Main Source Files

- `src/data_release.py`: public-dataset loading and preprocessing
- `src/model_runtime.py`: final trainability-aware hybrid quantum model and fusion pipeline
- `src/run_curated_benchmark.py`: final cross-domain benchmark used for the paper
- `src/run_ablation.py`: architectural ablation study
- `src/run_search_analysis.py`: trainability-efficiency search analysis
- `src/run_sensitivity.py`: sensitivity analysis over top-`k` experts and expert restarts
- `src/make_paper_figures.py`: generation of paper figures

## Environment Setup

Recommended:

1. Create a Python environment with Python `3.10+`
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## How To Run

Run all commands from the `Complete_code` folder.

### 1. Final benchmark

```bash
python -m src.run_curated_benchmark
```

This generates:

- `results/curated_metrics.csv`
- `results/curated_configs.json`

### 2. Ablation study

```bash
python -m src.run_ablation
```

This generates:

- `results/ablation_metrics.csv`
- `results/ablation_meta.json`

### 3. Trainability search analysis

```bash
python -m src.run_search_analysis
```

This generates:

- `results/search_analysis.csv`

### 4. Sensitivity analysis

```bash
python -m src.run_sensitivity
```

This generates:

- `results/sensitivity_metrics.csv`

### 5. Paper figures

```bash
python -m src.make_paper_figures
```

## Core Experimental Design

- Data split: stratified `70/15/15` for train/validation/test
- Random seed: `7`
- Metrics: Accuracy, Balanced Accuracy, F1-score, and AUC
- Classical baselines: `LogReg`, `RBF-SVM`, `MLP`
- Quantum baseline: `Fixed-HQNet`
- Proposed model: `TQ-HQNet-Fusion`

### TQ-HQNet key ideas

- adaptive classical compression to a qubit-compatible latent space
- trainability-aware search over shallow variational circuits
- ranking using validation quality, loss-drop behavior, and stability
- top-`k` compact quantum experts fused by a lightweight logistic head

## Included Final Results

This package already includes the key outputs used in the paper:

- `results/best_verified_metrics.csv`
- `results/ablation_metrics.csv`
- `results/search_analysis.csv`
- `results/sensitivity_metrics.csv`
- `results/figures/figure_main_benchmark.(png|pdf)`
- `results/figures/figure_ablation.(png|pdf)`
- `results/figures/trainability_sensitivity_(a).pdf`
- `results/figures/trainability_sensitivity_(b).pdf`

## Public Dataset Links

- Parkinsons (UCI): https://archive.ics.uci.edu/dataset/174/parkinsons
- Phishing Websites (UCI): https://archive.ics.uci.edu/dataset/327/phishing+websites
- Apple finance chart data (Plotly): https://raw.githubusercontent.com/plotly/datasets/master/finance-charts-apple.csv
- arXiv classification dataset (`ccdv/arxiv-classification` on Hugging Face): https://huggingface.co/datasets/ccdv/arxiv-classification

## Notes on Data Access

- `Parkinsons`, `PhishingWebsites`, and `AAPLDirection` are downloaded automatically if missing.
- `ArxivAIvsNE` is built automatically from the public `ccdv/arxiv-classification` dataset by keeping only labels `cs.AI` and `cs.NE`.
- Downloaded files are cached under `data_cache/` when the scripts are run.

## Reproducibility Notes

- Quantum training on simulators can show small run-to-run variation depending on environment and package versions.
- The included `results/` folder contains the finalized outputs used in the current paper draft.
- If exact numbers shift slightly after rerunning, use the included saved results as the reference paper assets.

## Suggested GitHub Upload

If you want a clean GitHub repository, upload this `Complete_code` folder as the main project directory. It already contains the runnable code, dependency list, final result files, and dataset links.
