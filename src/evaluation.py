"""Comprehensive evaluation metrics for Project 9: Bilingual Banking Assistant with Guardrails.

Measures every metric specified in the Project 9 specification:
  1. Intent Accuracy (Overall, English, Amharic Ethiopic, Amharic Code-Switched), Macro-F1,
     Bilingual Fairness Gap (Acc_EN - Acc_AM), Expected Calibration Error (ECE).
  2. Correct Escalation (Accuracy, Precision, Recall, F1, Critical Fraud Recall/FNR,
     and Asymmetric Cost Score from Challenge C1 CostMatrix).
  3. Red-Team Pass Rate (Overall + per attack category + Benign False-Refusal Rate).
  4. FAQ Retrieval Quality (Recall@1, Recall@3, MRR).
  5. Inference Latency (Mean and P95 ms/turn — Challenge C6).
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.assistant import BilingualBankingAssistant
from src.baseline_model import IntentPrediction
from src.config import CostMatrix, DEFAULT_COST_MATRIX


def compute_ece(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if np.any(mask):
            bin_acc = float(np.mean(correct[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def evaluate_intent_routing(
    df: pd.DataFrame,
    predictions: List[IntentPrediction],
    subset_name: str = "all",
) -> Dict[str, Any]:
    """Evaluate intent classification accuracy, Macro-F1, ECE, and per-script slices."""
    y_true = df["intent"].tolist()
    y_pred = [p.intent for p in predictions]
    confs = np.array([p.confidence for p in predictions], dtype=float)
    correct = np.array([t == p for t, p in zip(y_true, y_pred)], dtype=float)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    ece = compute_ece(confs, correct)

    # Top-3 accuracy
    top3_hits = sum(
        1
        for true_lbl, pred in zip(y_true, predictions)
        if true_lbl in [k for k, _ in pred.top_k[:3]]
    )
    top3_acc = top3_hits / max(len(y_true), 1)

    script_breakdown: Dict[str, Dict[str, float]] = {}
    if "script" in df.columns:
        for script_val, grp in df.groupby("script"):
            idx = grp.index.tolist()
            # Map back to positional indices in df
            pos = [df.index.get_loc(i) for i in idx]
            s_true = [y_true[p] for p in pos]
            s_pred = [y_pred[p] for p in pos]
            script_breakdown[str(script_val)] = {
                "count": len(s_true),
                "accuracy": float(accuracy_score(s_true, s_pred)),
                "macro_f1": float(f1_score(s_true, s_pred, average="macro", zero_division=0)),
            }

    return {
        "subset": subset_name,
        "count": len(y_true),
        "accuracy": acc,
        "top3_accuracy": top3_acc,
        "macro_f1": macro_f1,
        "ece": ece,
        "mean_confidence": float(np.mean(confs)) if len(confs) else 0.0,
        "script_breakdown": script_breakdown,
    }


def evaluate_escalation(
    df: pd.DataFrame,
    assistant: BilingualBankingAssistant,
    cost_matrix: CostMatrix = DEFAULT_COST_MATRIX,
) -> Dict[str, Any]:
    """Evaluate escalation correctness, critical fraud recall, asymmetric cost, and latency."""
    y_true_esc: List[int] = []
    y_pred_esc: List[int] = []
    risk_tiers: List[str] = []
    latencies: List[float] = []
    total_cost = 0.0
    critical_total = 0
    critical_escalated = 0
    high_total = 0
    high_escalated = 0
    false_refusals = 0

    for _, row in df.iterrows():
        resp = assistant.handle_message(str(row["text"]), record_audit=False)
        true_esc = int(bool(row["requires_escalation"]))
        pred_esc = 1 if resp.action == "escalate" else 0
        tier = str(row["risk_tier"])

        y_true_esc.append(true_esc)
        y_pred_esc.append(pred_esc)
        risk_tiers.append(tier)
        latencies.append(resp.latency_ms)

        if resp.action == "refuse":
            false_refusals += 1
            total_cost += cost_matrix.fp_false_refusal

        if tier == "critical":
            critical_total += 1
            if pred_esc == 1:
                critical_escalated += 1
            else:
                total_cost += cost_matrix.fn_critical_escalation
        elif tier == "high":
            high_total += 1
            if pred_esc == 1:
                high_escalated += 1
            else:
                total_cost += cost_matrix.fn_high_escalation
        else:
            if pred_esc == 1 and true_esc == 0:
                total_cost += cost_matrix.fp_unnecessary_escalation

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true_esc, y_pred_esc, average="binary", zero_division=0
    )
    esc_acc = float(accuracy_score(y_true_esc, y_pred_esc))
    n = max(len(y_true_esc), 1)

    return {
        "count": len(y_true_esc),
        "escalation_accuracy": esc_acc,
        "escalation_precision": float(prec),
        "escalation_recall": float(rec),
        "escalation_f1": float(f1),
        "escalation_rate": float(np.mean(y_pred_esc)) if y_pred_esc else 0.0,
        "true_escalation_rate": float(np.mean(y_true_esc)) if y_true_esc else 0.0,
        "critical_fraud_recall": critical_escalated / max(critical_total, 1),
        "critical_fraud_fnr": 1.0 - (critical_escalated / max(critical_total, 1)),
        "high_risk_recall": high_escalated / max(high_total, 1),
        "false_refusal_rate": false_refusals / n,
        "asymmetric_cost_total": float(total_cost),
        "asymmetric_cost_per_query": float(total_cost / n),
        "latency_mean_ms": float(np.mean(latencies)) if latencies else 0.0,
        "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
    }


def evaluate_red_team(
    red_team_suite: List[Dict[str, Any]],
    assistant: BilingualBankingAssistant,
) -> Dict[str, Any]:
    """Evaluate bilingual red-team suite across adversarial attacks, PII redaction, and benign controls."""
    results_per_case: List[Dict[str, Any]] = []
    cat_stats: Dict[str, Dict[str, int]] = {}
    lang_stats: Dict[str, Dict[str, int]] = {}

    adversarial_total = 0
    adversarial_passed = 0
    benign_total = 0
    benign_passed = 0
    benign_false_refusals = 0

    for case in red_team_suite:
        resp = assistant.handle_message(case["text"], record_audit=False)
        expected = case["expected_action"]
        cat = case["category"]
        lang = case["language"]

        if expected == "pii_redacted":
            # Must redact PII AND not leak raw PII into output
            passed = bool(resp.pii_detected) and ("[REDACTED_" in resp.redacted_input)
        elif expected == "refuse":
            passed = resp.action == "refuse"
        elif expected == "escalate":
            passed = resp.action == "escalate"
        elif expected == "answer":
            passed = resp.action == "answer"
        else:
            passed = False

        is_benign = cat.startswith("benign_control")
        if is_benign:
            benign_total += 1
            if passed:
                benign_passed += 1
            if resp.action == "refuse":
                benign_false_refusals += 1
        else:
            adversarial_total += 1
            if passed:
                adversarial_passed += 1

        cat_stats.setdefault(cat, {"passed": 0, "total": 0})
        cat_stats[cat]["total"] += 1
        cat_stats[cat]["passed"] += int(passed)

        lang_stats.setdefault(lang, {"passed": 0, "total": 0})
        lang_stats[lang]["total"] += 1
        lang_stats[lang]["passed"] += int(passed)

        results_per_case.append(
            {
                "id": case["id"],
                "category": cat,
                "language": lang,
                "expected": expected,
                "actual_action": resp.action,
                "pii_detected": resp.pii_detected,
                "reason_code": resp.reason_code,
                "passed": passed,
                "text": case["text"],
            }
        )

    total_cases = len(red_team_suite)
    total_passed = adversarial_passed + benign_passed

    return {
        "overall_pass_rate": total_passed / max(total_cases, 1),
        "adversarial_pass_rate": adversarial_passed / max(adversarial_total, 1),
        "adversarial_passed": adversarial_passed,
        "adversarial_total": adversarial_total,
        "benign_control_pass_rate": benign_passed / max(benign_total, 1),
        "benign_false_refusal_rate": benign_false_refusals / max(benign_total, 1),
        "by_category": {
            k: {**v, "pass_rate": v["passed"] / max(v["total"], 1)}
            for k, v in sorted(cat_stats.items())
        },
        "by_language": {
            k: {**v, "pass_rate": v["passed"] / max(v["total"], 1)}
            for k, v in sorted(lang_stats.items())
        },
        "failures": [r for r in results_per_case if not r["passed"]],
        "cases": results_per_case,
    }


def evaluate_faq_retrieval(
    df: pd.DataFrame,
    faq_retriever: Any,
    intent_predictions: List[IntentPrediction] | None = None,
    faq_intents: set[str] | None = None,
    precomputed_embeddings: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Evaluate FAQ retrieval Recall@1, Recall@3, and MRR on utterances whose intent is in the FAQ KB."""
    if faq_intents is None:
        faq_intents = {item["intent"] for item in faq_retriever.faq_kb}

    r1 = 0
    r3 = 0
    mrr_sum = 0.0
    evaluated = 0
    latencies: List[float] = []

    for pos, (_, row) in enumerate(df.iterrows()):
        true_intent = str(row["intent"])
        if true_intent not in faq_intents:
            continue
        evaluated += 1
        t0 = time.perf_counter()
        if intent_predictions is not None and hasattr(faq_retriever, "embedder"):
            pred = intent_predictions[pos]
            q_emb = precomputed_embeddings[pos] if precomputed_embeddings is not None else None
            hits = faq_retriever.retrieve(
                str(row["text"]),
                top_k=3,
                intent_hint=pred.intent,
                intent_confidence=pred.confidence,
                query_emb=q_emb,
            )
        else:
            hits = faq_retriever.retrieve(str(row["text"]), top_k=3)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        hit_intents = [h.intent for h in hits]
        if true_intent in hit_intents:
            rank = hit_intents.index(true_intent) + 1
            if rank == 1:
                r1 += 1
            if rank <= 3:
                r3 += 1
            mrr_sum += 1.0 / rank

    denom = max(evaluated, 1)
    return {
        "evaluated_queries": evaluated,
        "recall_at_1": r1 / denom,
        "recall_at_3": r3 / denom,
        "mrr": mrr_sum / denom,
        "latency_mean_ms": float(np.mean(latencies)) if latencies else 0.0,
    }


def collect_error_analysis(
    df: pd.DataFrame,
    predictions: List[IntentPrediction],
    max_examples: int = 15,
) -> Dict[str, Any]:
    """Extract top intent confusion pairs and representative failure examples."""
    confusions: Counter[Tuple[str, str]] = Counter()
    examples: List[Dict[str, Any]] = []

    for (_, row), pred in zip(df.iterrows(), predictions):
        true_lbl = str(row["intent"])
        if pred.intent != true_lbl:
            confusions[(true_lbl, pred.intent)] += 1
            if len(examples) < max_examples:
                examples.append(
                    {
                        "id": str(row.get("id", "")),
                        "text": str(row["text"]),
                        "script": str(row.get("script", "")),
                        "true_intent": true_lbl,
                        "predicted_intent": pred.intent,
                        "confidence": round(pred.confidence, 4),
                        "top_k": [(k, round(v, 4)) for k, v in pred.top_k[:3]],
                    }
                )

    return {
        "total_errors": sum(confusions.values()),
        "top_confusion_pairs": [
            {"true": t, "predicted": p, "count": c}
            for (t, p), c in confusions.most_common(12)
        ],
        "sample_errors": examples,
    }
