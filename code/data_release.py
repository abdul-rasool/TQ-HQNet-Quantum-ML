from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import pyarrow as pa
import pyarrow.ipc as ipc
from datasets import load_dataset
from scipy.io import arff
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_CACHE = ROOT / "data_cache"
RAW_CACHE = DATA_CACHE / "raw"


@dataclass
class DatasetBundle:
    name: str
    modality: str
    X: np.ndarray | list[str]
    y: np.ndarray


@dataclass
class PreparedDataset:
    name: str
    modality: str
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]


def ensure_cache_dirs() -> None:
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    RAW_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(DATA_CACHE / "hf")
    os.environ["HF_DATASETS_CACHE"] = str(DATA_CACHE / "hf" / "datasets")


def download_if_missing(url: str, path: Path) -> Path:
    ensure_cache_dirs()
    if not path.exists():
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def load_arff_dataset(path: Path, target_col: str) -> tuple[pd.DataFrame, pd.Series]:
    data, _ = arff.loadarff(path)
    frame = pd.DataFrame(data)
    for col in frame.columns:
        if frame[col].dtype == object:
            frame[col] = frame[col].apply(
                lambda v: v.decode("utf-8") if isinstance(v, bytes) else v
            )
    target = frame[target_col]
    X = frame.drop(columns=[target_col])
    return X, target


def load_eeg_eye_state() -> DatasetBundle:
    path = download_if_missing(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00264/EEG%20Eye%20State.arff",
        RAW_CACHE / "EEG_Eye_State.arff",
    )
    X_frame, y_series = load_arff_dataset(path, target_col="eyeDetection")
    X = X_frame.astype(float).to_numpy()
    y = y_series.astype(int).to_numpy()
    return DatasetBundle(name="EEGEyeState", modality="tabular", X=X, y=y)


def load_phishing() -> DatasetBundle:
    path = download_if_missing(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00327/Training%20Dataset.arff",
        RAW_CACHE / "Phishing_Training_Dataset.arff",
    )
    X_frame, y_series = load_arff_dataset(path, target_col="Result")
    X = X_frame.astype(float).to_numpy()
    y = (y_series.astype(int) > 0).astype(int).to_numpy()
    return DatasetBundle(name="PhishingWebsites", modality="tabular", X=X, y=y)


def load_finance() -> DatasetBundle:
    path = download_if_missing(
        "https://raw.githubusercontent.com/plotly/datasets/master/finance-charts-apple.csv",
        RAW_CACHE / "finance_charts_apple.csv",
    )
    frame = pd.read_csv(path)
    numeric_cols = [
        "AAPL.Open",
        "AAPL.High",
        "AAPL.Low",
        "AAPL.Close",
        "AAPL.Volume",
        "AAPL.Adjusted",
        "dn",
        "mavg",
        "up",
    ]
    X = frame[numeric_cols].astype(float).to_numpy()
    y = frame["direction"].map({"Increasing": 1, "Decreasing": 0}).astype(int).to_numpy()
    return DatasetBundle(name="AAPLDirection", modality="tabular", X=X, y=y)


def load_pubmedqa_raw() -> DatasetBundle:
    path = download_if_missing(
        "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json",
        RAW_CACHE / "pubmedqa_ori_pqal.json",
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    texts: list[str] = []
    labels: list[int] = []
    for item in raw.values():
        if item["final_decision"] not in {"yes", "no"}:
            continue
        question = item["QUESTION"]
        contexts = " ".join(item["CONTEXTS"])
        texts.append(f"{question} {contexts}")
        labels.append(1 if item["final_decision"] == "yes" else 0)
    return DatasetBundle(
        name="PubMedQA",
        modality="text",
        X=texts,
        y=np.asarray(labels, dtype=int),
    )


def load_parkinsons() -> DatasetBundle:
    path = download_if_missing(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data",
        RAW_CACHE / "parkinsons.data",
    )
    frame = pd.read_csv(path)
    X = frame.drop(columns=["name", "status"]).astype(float).to_numpy()
    y = frame["status"].astype(int).to_numpy()
    return DatasetBundle(name="Parkinsons", modality="tabular", X=X, y=y)


def load_arxiv_ai_vs_ne() -> DatasetBundle:
    ensure_cache_dirs()
    base = DATA_CACHE / "hf" / "datasets" / "ccdv___arxiv-classification" / "default" / "0.0.0"
    texts: list[str] = []
    labels: list[int] = []

    if base.exists():
        hashes = [p for p in base.iterdir() if p.is_dir()]
        if hashes:
            dataset_dir = hashes[0]
            for arrow_file in dataset_dir.glob("*.arrow"):
                table = ipc.open_stream(pa.memory_map(str(arrow_file), "r")).read_all().to_pydict()
                texts.extend([txt for txt, lab in zip(table["text"], table["label"]) if lab in (2, 9)])
                labels.extend([1 if lab == 2 else 0 for lab in table["label"] if lab in (2, 9)])

    if not texts:
        for split in ("train", "validation", "test"):
            ds = load_dataset("ccdv/arxiv-classification", split=split)
            frame = ds.to_pandas()
            subset = frame[frame["label"].isin([2, 9])]
            texts.extend(subset["text"].tolist())
            labels.extend((subset["label"] == 2).astype(int).tolist())

    return DatasetBundle(
        name="ArxivAIvsNE",
        modality="text",
        X=texts,
        y=np.asarray(labels, dtype=int),
    )


def load_all_datasets() -> list[DatasetBundle]:
    return [
        load_eeg_eye_state(),
        load_phishing(),
        load_finance(),
        load_pubmedqa_raw(),
    ]


def stratified_subsample(
    X: np.ndarray | list[str],
    y: np.ndarray,
    sample_size: int,
    seed: int,
) -> tuple[np.ndarray | list[str], np.ndarray]:
    if sample_size >= len(y):
        return X, y

    indices = np.arange(len(y))
    sampled_idx, _ = train_test_split(
        indices,
        train_size=sample_size,
        random_state=seed,
        stratify=y,
    )
    sampled_idx = np.sort(sampled_idx)
    if isinstance(X, list):
        X_out = [X[i] for i in sampled_idx]
    else:
        X_out = X[sampled_idx]
    return X_out, y[sampled_idx]


def make_feature_pipeline(modality: str, latent_dim: int, seed: int) -> Pipeline:
    if modality == "text":
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=1200,
                        ngram_range=(1, 2),
                        min_df=2,
                        stop_words="english",
                    ),
                ),
                ("select", SelectKBest(score_func=chi2, k=min(latent_dim * 20, 1200))),
                ("svd", TruncatedSVD(n_components=latent_dim, random_state=seed)),
                ("scaler", StandardScaler()),
            ]
        )

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("select", SelectKBest(score_func=mutual_info_classif, k=latent_dim)),
        ]
    )


def prepare_dataset(
    bundle: DatasetBundle,
    latent_dim: int = 8,
    sample_size: int = 600,
    seed: int = 7,
) -> PreparedDataset:
    X_raw, y = stratified_subsample(bundle.X, bundle.y, sample_size=sample_size, seed=seed)

    X_train_raw, X_hold_raw, y_train, y_hold = train_test_split(
        X_raw,
        y,
        test_size=0.30,
        random_state=seed,
        stratify=y,
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_hold_raw,
        y_hold,
        test_size=0.50,
        random_state=seed,
        stratify=y_hold,
    )

    pipeline = make_feature_pipeline(bundle.modality, latent_dim=latent_dim, seed=seed)
    X_train = pipeline.fit_transform(X_train_raw, y_train)
    X_val = pipeline.transform(X_val_raw)
    X_test = pipeline.transform(X_test_raw)

    q_scale = MinMaxScaler(feature_range=(-1.0, 1.0))
    X_train = q_scale.fit_transform(X_train)
    X_val = q_scale.transform(X_val)
    X_test = q_scale.transform(X_test)

    feature_names = [f"z{i + 1}" for i in range(X_train.shape[1])]
    return PreparedDataset(
        name=bundle.name,
        modality=bundle.modality,
        X_train=np.asarray(X_train, dtype=float),
        X_val=np.asarray(X_val, dtype=float),
        X_test=np.asarray(X_test, dtype=float),
        y_train=np.asarray(y_train, dtype=int),
        y_val=np.asarray(y_val, dtype=int),
        y_test=np.asarray(y_test, dtype=int),
        feature_names=feature_names,
    )
