# TQ-HQNet 

This folder contains the runnable code for:

**TQ-HQNet: A Trainability-Aware and Qubit-Efficient Hybrid Quantum Neural Network for Cross-Domain Learning on Heterogeneous Data**

## What This Project Does

TQ-HQNet is a hybrid quantum-classical learning framework designed for cross-domain binary classification under strict qubit budgets. The project studies whether trainability-aware circuit selection and multi-expert quantum fusion can improve over a fixed hybrid quantum baseline across heterogeneous domains.

The final benchmark covers four domains:

- `Parkinsons`: neurological disorder diagnosis from voice features
- `PhishingWebsites`: phishing detection from handcrafted website features
- `AAPLDirection`: financial direction prediction from stock indicators
- `ArxivAIvsNE`: scientific-document classification using a binary subset of arXiv papers (`cs.AI` vs `cs.NE`)



## Main Source Files

- `code/data_release.py`: public-dataset loading and preprocessing
- `code/model_runtime.py`: final trainability-aware hybrid quantum model and fusion pipeline
- `code/run_curated_benchmark.py`: final cross-domain benchmark used for the paper
- `code/run_ablation.py`: architectural ablation study
- `code/run_search_analysis.py`: trainability-efficiency search analysis
- `code/run_sensitivity.py`: sensitivity analysis over top-`k` experts and expert restarts
- `code/make_paper_figures.py`: generation of paper figures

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

- `curated_metrics.csv`
- `curated_configs.json`

### 2. Ablation study

```bash
python -m src.run_ablation
```

This generates:

- `ablation_metrics.csv`
- `ablation_meta.json`

### 3. Trainability search analysis

```bash
python -m src.run_search_analysis
```

This generates:

- `search_analysis.csv`

### 4. Sensitivity analysis

```bash
python -m src.run_sensitivity
```

This generates:

- `sensitivity_metrics.csv`

### 5. Paper figures

```bash
python -m src.make_paper_figures
```



## Public Dataset Links

- Parkinsons (UCI): https://archive.ics.uci.edu/dataset/174/parkinsons
- Phishing Websites (UCI): https://archive.ics.uci.edu/dataset/327/phishing+websites
- Apple finance chart data (Plotly): https://raw.githubusercontent.com/plotly/datasets/master/finance-charts-apple.csv
- arXiv classification dataset (`ccdv/arxiv-classification` on Hugging Face): https://huggingface.co/datasets/ccdv/arxiv-classification

## Notes on Data Access

- `Splice-junction Gene Sequences`, dataset is later used instead of arXiv classification dataset. This repo needs to be updated later with new results of `Splice-junction Gene Sequences` [UCI Machine Learning Repository, Available: https://doi.org/10.24432/C5M888]

- `Parkinsons`, `PhishingWebsites`, and `AAPLDirection` are downloaded automatically if missing.
- `ArxivAIvsNE` is built automatically from the public `ccdv/arxiv-classification` dataset by keeping only labels `cs.AI` and `cs.NE`.
- Downloaded files are cached under `data_cache/` when the scripts are run.


## Citation

A related paper has been submitted to an International IEEE conference. 
