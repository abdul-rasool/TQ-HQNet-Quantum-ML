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
from sklearn.model_selection import train_test_split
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
    min_maxiter = max(2 * num_qubits * ansatz_reps + 2, maxiter)

    def callback(_weights: np.ndarray, objective: float) -> None:
        losses.append(float(objective))

    vqc = VQC(
        num_qubits=num_qubits,
        feature_map=build_reupload_feature_map(num_qubits, feature_reps),
        ansatz=build_trainable_ansatz(num_qubits, ansatz_reps),
        optimizer=COBYLA(maxiter=min_maxiter),
        callback=callback,
    )
    vqc.fit(X_train[:, :num_qubits], y_train)
    y_pred = vqc.predict(X_eval[:, :num_qubits])
    probs = vqc.predict_proba(X_eval[:, :num_qubits])[:, 1]
    metrics = compute_metrics(y_eval, y_pred, probs)
    return vqc, metrics, losses


def fit_vqc_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_qubits: int,
    feature_reps: int,
    ansatz_reps: int,
    maxiter: int,
) -> tuple[VQC, list[float]]:
    losses: list[float] = []
    min_maxiter = max(2 * num_qubits * ansatz_reps + 2, maxiter)

    def callback(_weights: np.ndarray, objective: float) -> None:
        losses.append(float(objective))

    vqc = VQC(
        num_qubits=num_qubits,
        feature_map=build_reupload_feature_map(num_qubits, feature_reps),
        ansatz=build_trainable_ansatz(num_qubits, ansatz_reps),
        optimizer=COBYLA(maxiter=min_maxiter),
        callback=callback,
    )
    vqc.fit(X_train[:, :num_qubits], y_train)
    return vqc, losses


def rank_candidate(metrics: dict[str, float], losses: list[float], complexity: int) -> tuple[float, float, float, float]:
    loss_drop = float(losses[0] - losses[-1]) if len(losses) >= 2 else 0.0
    stability = -float(np.std(losses)) if losses else 0.0
    return (
        metrics["balanced_accuracy"],
        metrics["auc"],
        loss_drop / max(complexity, 1),
        stability,
    )


def search_tq_hqnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    search_qubits: list[int],
    feature_reps_list: list[int],
    ansatz_reps_list: list[int],
    search_iters: int,
    restarts: int = 2,
    epsilon: float = 0.02,
) -> tuple[CandidateResult, list[CandidateResult]]:
    candidates: list[CandidateResult] = []
    for num_qubits, feature_reps, ansatz_reps in product(
        search_qubits,
        feature_reps_list,
        ansatz_reps_list,
    ):
        best_metrics = None
        best_losses: list[float] = []
        complexity = num_qubits * (feature_reps + ansatz_reps)
        for _ in range(restarts):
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
            if best_metrics is None or rank_candidate(metrics, losses, complexity) > rank_candidate(best_metrics, best_losses, complexity):
                best_metrics = metrics
                best_losses = losses

        assert best_metrics is not None
        loss_drop = float(best_losses[0] - best_losses[-1]) if len(best_losses) >= 2 else 0.0
        loss_std = float(np.std(best_losses)) if best_losses else 0.0
        candidates.append(
            CandidateResult(
                num_qubits=num_qubits,
                feature_reps=feature_reps,
                ansatz_reps=ansatz_reps,
                complexity=complexity,
                val_accuracy=best_metrics["accuracy"],
                val_balanced_accuracy=best_metrics["balanced_accuracy"],
                val_f1=best_metrics["f1"],
                val_auc=best_metrics["auc"],
                loss_drop=loss_drop,
                loss_std=loss_std,
                losses=best_losses,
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
    search_restarts: int = 2,
    final_restarts: int = 3,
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
        restarts=search_restarts,
    )
    X_fit = np.vstack([X_train, X_val])
    y_fit = np.concatenate([y_train, y_val])
    prob_runs = []
    loss_runs: list[list[float]] = []
    for _ in range(final_restarts):
        model, _, losses = train_vqc(
            X_fit,
            y_fit,
            X_test,
            y_test,
            num_qubits=selected.num_qubits,
            feature_reps=selected.feature_reps,
            ansatz_reps=selected.ansatz_reps,
            maxiter=final_iters,
        )
        prob_runs.append(model.predict_proba(X_test[:, : selected.num_qubits])[:, 1])
        loss_runs.append(losses)

    avg_probs = np.mean(np.vstack(prob_runs), axis=0)
    y_pred = (avg_probs >= 0.5).astype(int)
    test_metrics = compute_metrics(y_test, y_pred, avg_probs)
    representative_losses = max(
        loss_runs,
        key=lambda losses: (
            float(losses[0] - losses[-1]) if len(losses) >= 2 else -1e9,
            -float(np.std(losses)) if losses else -1e9,
        ),
    )
    return selected, test_metrics, search_results, representative_losses


def select_top_candidates(
    search_results: list[CandidateResult],
    top_k: int = 3,
) -> list[CandidateResult]:
    ranked = sorted(
        search_results,
        key=lambda c: (
            c.val_balanced_accuracy,
            c.val_auc,
            c.val_f1,
            c.loss_drop / max(c.complexity, 1),
            -c.loss_std,
            -c.complexity,
        ),
        reverse=True,
    )
    chosen: list[CandidateResult] = []
    seen = set()
    for candidate in ranked:
        signature = (candidate.num_qubits, candidate.feature_reps, candidate.ansatz_reps)
        if signature in seen:
            continue
        chosen.append(candidate)
        seen.add(signature)
        if len(chosen) == top_k:
            break
    return chosen


def quantum_feature_bank(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    candidates: list[CandidateResult],
    maxiter: int,
    restarts: int,
) -> tuple[np.ndarray, list[list[float]]]:
    feature_cols = []
    loss_bank: list[list[float]] = []
    for candidate in candidates:
        best_model = None
        best_losses: list[float] = []
        best_metric = (-1e9, -1e9, -1e9, -1e9)
        for _ in range(restarts):
            model, losses = fit_vqc_model(
                X_train,
                y_train,
                num_qubits=candidate.num_qubits,
                feature_reps=candidate.feature_reps,
                ansatz_reps=candidate.ansatz_reps,
                maxiter=maxiter,
            )
            train_probs = model.predict_proba(X_train[:, : candidate.num_qubits])[:, 1]
            train_pred = (train_probs >= 0.5).astype(int)
            train_metrics = compute_metrics(y_train, train_pred, train_probs)
            metric = rank_candidate(train_metrics, losses, candidate.complexity)
            if metric > best_metric:
                best_metric = metric
                best_model = model
                best_losses = losses

        assert best_model is not None
        eval_probs = best_model.predict_proba(X_eval[:, : candidate.num_qubits])[:, 1]
        feature_cols.append(eval_probs.reshape(-1, 1))
        loss_bank.append(best_losses)

    feature_bank = np.hstack(feature_cols)
    feature_summary = np.column_stack(
        [
            feature_bank.mean(axis=1),
            feature_bank.std(axis=1),
            feature_bank.max(axis=1),
            feature_bank.min(axis=1),
        ]
    )
    return np.hstack([feature_bank, feature_summary]), loss_bank


def fit_fusion_tq_hqnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    search_qubits: list[int],
    feature_reps_list: list[int],
    ansatz_reps_list: list[int],
    search_iters: int = 10,
    final_iters: int = 16,
    search_restarts: int = 2,
    expert_restarts: int = 2,
    top_k: int = 3,
    seed: int = 7,
) -> tuple[list[CandidateResult], dict[str, float], list[CandidateResult], list[list[float]]]:
    _, search_results = search_tq_hqnet(
        X_train,
        y_train,
        X_val,
        y_val,
        search_qubits=search_qubits,
        feature_reps_list=feature_reps_list,
        ansatz_reps_list=ansatz_reps_list,
        search_iters=search_iters,
        restarts=search_restarts,
    )
    top_candidates = select_top_candidates(search_results, top_k=top_k)

    X_expert, X_head, y_expert, y_head = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=seed,
        stratify=y_train,
    )

    head_q_train, expert_loss_bank = quantum_feature_bank(
        X_expert,
        y_expert,
        X_head,
        top_candidates,
        maxiter=final_iters,
        restarts=expert_restarts,
    )
    val_q_train, _ = quantum_feature_bank(
        X_expert,
        y_expert,
        X_val,
        top_candidates,
        maxiter=final_iters,
        restarts=1,
    )

    fusion_train_X = np.vstack(
        [
            np.hstack([X_head, head_q_train]),
            np.hstack([X_val, val_q_train]),
        ]
    )
    fusion_train_y = np.concatenate([y_head, y_val])

    X_fit = np.vstack([X_train, X_val])
    y_fit = np.concatenate([y_train, y_val])
    test_q_features, _ = quantum_feature_bank(
        X_fit,
        y_fit,
        X_test,
        top_candidates,
        maxiter=final_iters,
        restarts=expert_restarts,
    )

    fusion_model = LogisticRegression(
        max_iter=1200,
        C=0.8,
        class_weight="balanced",
        random_state=seed,
    )
    fusion_model.fit(fusion_train_X, fusion_train_y)
    X_test_fusion = np.hstack([X_test, test_q_features])
    test_probs = fusion_model.predict_proba(X_test_fusion)[:, 1]
    test_pred = (test_probs >= 0.5).astype(int)
    test_metrics = compute_metrics(y_test, test_pred, test_probs)
    return top_candidates, test_metrics, search_results, expert_loss_bank


def fit_fusion_with_candidates(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    candidates: list[CandidateResult],
    final_iters: int = 16,
    expert_restarts: int = 2,
    seed: int = 7,
) -> tuple[list[CandidateResult], dict[str, float], list[list[float]]]:
    X_expert, X_head, y_expert, y_head = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=seed,
        stratify=y_train,
    )

    head_q_train, expert_loss_bank = quantum_feature_bank(
        X_expert,
        y_expert,
        X_head,
        candidates,
        maxiter=final_iters,
        restarts=expert_restarts,
    )
    val_q_train, _ = quantum_feature_bank(
        X_expert,
        y_expert,
        X_val,
        candidates,
        maxiter=final_iters,
        restarts=1,
    )

    fusion_train_X = np.vstack(
        [
            np.hstack([X_head, head_q_train]),
            np.hstack([X_val, val_q_train]),
        ]
    )
    fusion_train_y = np.concatenate([y_head, y_val])

    X_fit = np.vstack([X_train, X_val])
    y_fit = np.concatenate([y_train, y_val])
    test_q_features, _ = quantum_feature_bank(
        X_fit,
        y_fit,
        X_test,
        candidates,
        maxiter=final_iters,
        restarts=expert_restarts,
    )

    fusion_model = LogisticRegression(
        max_iter=1200,
        C=0.8,
        class_weight="balanced",
        random_state=seed,
    )
    fusion_model.fit(fusion_train_X, fusion_train_y)
    X_test_fusion = np.hstack([X_test, test_q_features])
    test_probs = fusion_model.predict_proba(X_test_fusion)[:, 1]
    test_pred = (test_probs >= 0.5).astype(int)
    test_metrics = compute_metrics(y_test, test_pred, test_probs)
    return candidates, test_metrics, expert_loss_bank
