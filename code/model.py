from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit_machine_learning.optimizers import COBYLA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


@dataclass
class CandidateResult:
    num_qubits: int
    feature_reps: int
    ansatz_reps: int
    complexity: int
    val_accuracy: float
    val_balanced_accuracy: float
    val_f1: float
    val_auc: float
    loss_drop: float
    loss_std: float
    losses: list[float]


def build_reupload_feature_map(num_qubits: int, reps: int) -> QuantumCircuit:
    x = ParameterVector("x", num_qubits)
    qc = QuantumCircuit(num_qubits)
    for rep in range(reps):
        scale = rep + 1
        for q in range(num_qubits):
            qc.ry(scale * x[q], q)
            qc.rz(0.5 * scale * x[q], q)
        for q in range(num_qubits - 1):
            qc.cz(q, q + 1)
        if num_qubits > 2:
            qc.cz(num_qubits - 1, 0)
    return qc


def build_trainable_ansatz(num_qubits: int, reps: int) -> QuantumCircuit:
    theta = ParameterVector("theta", 2 * num_qubits * reps)
    qc = QuantumCircuit(num_qubits)
    idx = 0
    for _ in range(reps):
        for q in range(num_qubits):
            qc.ry(theta[idx], q)
            idx += 1
        for q in range(num_qubits):
            qc.rz(theta[idx], q)
            idx += 1
        for q in range(num_qubits - 1):
            qc.cx(q, q + 1)
        if num_qubits > 2:
            qc.cx(num_qubits - 1, 0)
    return qc


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None) -> dict[str, float]:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        metrics["auc"] = roc_auc_score(y_true, y_score)
    else:
        metrics["auc"] = float("nan")
    return metrics


def evaluate_classifier(model, X_train, y_train, X_test, y_test) -> dict[str, float]:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_score = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)
        if probs.ndim == 2 and probs.shape[1] > 1:
            y_score = probs[:, 1]
    return compute_metrics(y_test, y_pred, y_score)


def run_classical_baselines(X_train, y_train, X_test, y_test, seed: int) -> list[dict[str, float | str]]:
    models = {
        "LogReg": LogisticRegression(max_iter=1000, random_state=seed),
        "RBF-SVM": SVC(kernel="rbf", probability=True, random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=seed),
    }
    rows = []
    for name, model in models.items():
        metrics = evaluate_classifier(model, X_train, y_train, X_test, y_test)
        rows.append({"model": name, **metrics})
    return rows


def train_vqc(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    num_qubits: int,
    feature_reps: int,
    ansatz_reps: int,
    maxiter: int,
) -> tuple[VQC, dict[str, float], list[float]]:
    losses: list[float] = []

    def callback(_weights: np.ndarray, objective: float) -> None:
        losses.append(float(objective))

    vqc = VQC(
        num_qubits=num_qubits,
        feature_map=build_reupload_feature_map(num_qubits, feature_reps),
        ansatz=build_trainable_ansatz(num_qubits, ansatz_reps),
        optimizer=COBYLA(maxiter=maxiter),
        callback=callback,
    )
    vqc.fit(X_train[:, :num_qubits], y_train)
    y_pred = vqc.predict(X_eval[:, :num_qubits])
    probs = vqc.predict_proba(X_eval[:, :num_qubits])[:, 1]
    metrics = compute_metrics(y_eval, y_pred, probs)
    return vqc, metrics, losses


def search_tq_hqnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    search_qubits: list[int],
    feature_reps_list: list[int],
    ansatz_reps_list: list[int],
    search_iters: int,
    epsilon: float = 0.02,
) -> tuple[CandidateResult, list[CandidateResult]]:
    candidates: list[CandidateResult] = []
    for num_qubits, feature_reps, ansatz_reps in product(
        search_qubits,
        feature_reps_list,
        ansatz_reps_list,
    ):
        _, metrics, losses = train_vqc(
            X_train,
            y_train,
            X_val,
            y_val,
            num_qubits=num_qubits,
            feature_reps=feature_reps,
            ansatz_reps=ansatz_reps,
            maxiter=search_iters,
        )
        loss_drop = float(losses[0] - losses[-1]) if len(losses) >= 2 else 0.0
        loss_std = float(np.std(losses)) if losses else 0.0
        candidates.append(
            CandidateResult(
                num_qubits=num_qubits,
                feature_reps=feature_reps,
                ansatz_reps=ansatz_reps,
                complexity=num_qubits * (feature_reps + ansatz_reps),
                val_accuracy=metrics["accuracy"],
                val_balanced_accuracy=metrics["balanced_accuracy"],
                val_f1=metrics["f1"],
                val_auc=metrics["auc"],
                loss_drop=loss_drop,
                loss_std=loss_std,
                losses=losses,
            )
        )

    best_val = max(c.val_balanced_accuracy for c in candidates)
    shortlisted = [c for c in candidates if c.val_balanced_accuracy >= best_val - epsilon]
    selected = max(
        shortlisted,
        key=lambda c: (
            c.loss_drop / max(c.complexity, 1),
            c.val_f1,
            -c.complexity,
        ),
    )
    return selected, candidates


def fit_fixed_hqnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_qubits: int = 4,
    feature_reps: int = 2,
    ansatz_reps: int = 2,
    maxiter: int = 40,
) -> tuple[dict[str, float], list[float]]:
    _, metrics, losses = train_vqc(
        X_train,
        y_train,
        X_test,
        y_test,
        num_qubits=num_qubits,
        feature_reps=feature_reps,
        ansatz_reps=ansatz_reps,
        maxiter=maxiter,
    )
    return metrics, losses


def fit_selected_tq_hqnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    search_qubits: list[int],
    feature_reps_list: list[int],
    ansatz_reps_list: list[int],
    search_iters: int = 12,
    final_iters: int = 40,
) -> tuple[CandidateResult, dict[str, float], list[CandidateResult], list[float]]:
    selected, search_results = search_tq_hqnet(
        X_train,
        y_train,
        X_val,
        y_val,
        search_qubits=search_qubits,
        feature_reps_list=feature_reps_list,
        ansatz_reps_list=ansatz_reps_list,
        search_iters=search_iters,
    )
    X_fit = np.vstack([X_train, X_val])
    y_fit = np.concatenate([y_train, y_val])
    _, test_metrics, losses = train_vqc(
        X_fit,
        y_fit,
        X_test,
        y_test,
        num_qubits=selected.num_qubits,
        feature_reps=selected.feature_reps,
        ansatz_reps=selected.ansatz_reps,
        maxiter=final_iters,
    )
    return selected, test_metrics, search_results, losses
