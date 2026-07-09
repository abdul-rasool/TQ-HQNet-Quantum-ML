from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_CACHE = ROOT / "data_cache"
HF_HOME = DATA_CACHE / "hf"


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
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_HOME)
    os.environ["HF_DATASETS_CACHE"] = str(HF_HOME / "datasets")
    os.environ["HF_HUB_CACHE"] = str(HF_HOME / "hub")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


def load_eeg_eye_state() -> DatasetBundle:
    ensure_cache_dirs()
    ds = fetch_openml(data_id=1471, as_frame=True, data_home=str(DATA_CACHE))
    frame = ds.frame.copy()
    X = frame.drop(columns=["Class"]).astype(float).to_numpy()
    y = frame["Class"].astype(int).to_numpy()
    return DatasetBundle(name="EEGEyeState", modality="tabular", X=X, y=y)


def load_phishing() -> DatasetBundle:
    ensure_cache_dirs()
    ds = fetch_openml(
        name="PhishingWebsites",
        version=1,
        as_frame=True,
        data_home=str(DATA_CACHE),
    )
    frame = ds.frame.copy()
    X = frame.drop(columns=["Result"]).astype(float).to_numpy()
    y = (frame["Result"].astype(int) > 0).astype(int).to_numpy()
    return DatasetBundle(name="PhishingWebsites", modality="tabular", X=X, y=y)


def load_finance() -> DatasetBundle:
    url = "https://raw.githubusercontent.com/plotly/datasets/master/finance-charts-apple.csv"
    frame = pd.read_csv(url)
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


def load_pubmedqa() -> DatasetBundle:
    ensure_cache_dirs()
    from datasets import load_dataset

    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    frame = ds.to_pandas()
    frame = frame[frame["final_decision"].isin(["yes", "no"])].reset_index(drop=True)

    def build_text(row: pd.Series) -> str:
        contexts = " ".join(row["context"]["contexts"])
        return f"{row['question']} {contexts}"

    texts = frame.apply(build_text, axis=1).tolist()
    y = frame["final_decision"].map({"yes": 1, "no": 0}).astype(int).to_numpy()
    return DatasetBundle(name="PubMedQA", modality="text", X=texts, y=y)


def load_all_datasets() -> list[DatasetBundle]:
    return [
        load_eeg_eye_state(),
        load_phishing(),
        load_finance(),
        load_pubmedqa(),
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
                ("svd", TruncatedSVD(n_components=latent_dim, random_state=seed)),
                ("scaler", StandardScaler()),
            ]
        )

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=latent_dim, random_state=seed)),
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
