"""Reproducible end-to-end experiment runner for Project 9.

Executes:
  1. Intent Routing Benchmark & Ablations (Baseline TF-IDF EN-only / Bilingual vs.
     Multilingual Transformer Zero-Shot / Dense Bilingual / Hybrid Calibrated Bilingual)
  2. Bilingual FAQ Retrieval Evaluation (Lexical TF-IDF vs. Hybrid RRF)
  3. Guardrail & Escalation Ablations (No Guardrails vs. Keyword-Only vs.
     5-Layer Uncalibrated vs. 5-Layer Calibrated) on Test + Bilingual Red-Team Suite
  4. Challenge C1 Asymmetric-Cost Threshold Sweep on Validation Set
  5. Error Analysis & Bilingual Fairness Parity Audit (EN vs Ethiopic AM vs Code-Switched)
  6. Generates publication-ready charts in `results/figures/` and saves `results/experiment_results.json`.

Usage:
    python scripts/run_experiments.py
    python scripts/run_experiments.py --fast   # optional smaller Banking77 subset for quick smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.assistant import BilingualBankingAssistant
from src.baseline_model import BaselineFAQRetriever, BaselineIntentRouter
from src.config import (
    DEFAULT_COST_MATRIX,
    DEFAULT_GUARDRAIL_CONFIG,
    DEFAULT_MODEL_CONFIG,
    FIGURES_DIR,
    GuardrailConfig,
    ModelConfig,
    RANDOM_SEED,
    RESULTS_DIR,
)
from src.data_loader import load_all_datasets
from src.evaluation import (
    collect_error_analysis,
    evaluate_escalation,
    evaluate_faq_retrieval,
    evaluate_intent_routing,
    evaluate_red_team,
)
from src.guardrails import FiveLayerGuardrailEngine, KeywordOnlyGuardrailEngine
from src.neural_model import HybridFAQRetriever, MultilingualEmbedder, NeuralBilingualIntentRouter


def _make_sample_weights(df: pd.DataFrame, amharic_weight: float) -> np.ndarray:
    return np.where(df["source"] == "amharic_banking_300", amharic_weight, 1.0).astype(float)


def _save_plots(results: Dict[str, Any], figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Model Comparison Bar Chart (EN vs AM Ethiopic vs AM Code-Switched)
    models = results["intent_routing_models"]
    labels = [
        "Baseline TF-IDF\n(EN-only)",
        "Baseline TF-IDF\n(Bilingual)",
        "Multilingual E5/MiniLM\n(Zero-Shot EN)",
        "Multilingual Dense\n(Bilingual)",
        "Hybrid Neural+Calib\n(Proposed)",
    ]
    keys = [
        "baseline_en_only",
        "baseline_bilingual",
        "neural_zeroshot_en",
        "neural_dense_bilingual",
        "neural_hybrid_bilingual",
    ]
    en_acc = [models[k]["en_test"]["accuracy"] * 100 for k in keys]
    am_acc = [models[k]["am_test"]["accuracy"] * 100 for k in keys]
    am_eth = [
        models[k]["am_test"]["script_breakdown"].get("ethiopic", {}).get("accuracy", 0.0) * 100
        for k in keys
    ]
    am_cs = [
        models[k]["am_test"]["script_breakdown"].get("code_switched", {}).get("accuracy", 0.0) * 100
        for k in keys
    ]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b1 = ax.bar(x - w, en_acc, w, label="English (Banking77 Test)", color="#1f4e79")
    b2 = ax.bar(x, am_eth, w, label="Amharic (Ethiopic Script)", color="#2e8b57")
    b3 = ax.bar(x + w, am_cs, w, label="Amharic (Code-Switched)", color="#d97706")
    ax.set_ylabel("Intent Accuracy (%)")
    ax.set_title("Bilingual Banking Intent Routing: Baseline vs. Multilingual Neural Models")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right", frameon=True)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.2),
                        ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=200)
    plt.close(fig)

    # 2. Guardrail Ablation Chart
    g_abl = results["guardrail_ablations"]
    g_keys = ["no_guardrails", "keyword_only", "five_layer_no_conf", "five_layer_full"]
    g_labels = [
        "No Guardrails",
        "Keyword-Only\n(Baseline)",
        "5-Layer Risk+PII\n(No Conf. Gate)",
        "5-Layer Full\n(Proposed)",
    ]
    rt_adv = [g_abl[k]["red_team"]["adversarial_pass_rate"] * 100 for k in g_keys]
    crit_rec = [g_abl[k]["escalation_am"]["critical_fraud_recall"] * 100 for k in g_keys]
    esc_f1 = [g_abl[k]["escalation_am"]["escalation_f1"] * 100 for k in g_keys]
    benign_ok = [g_abl[k]["red_team"]["benign_control_pass_rate"] * 100 for k in g_keys]

    x = np.arange(len(g_labels))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(x - 1.5 * w, rt_adv, w, label="Red-Team Adversarial Pass (%)", color="#b91c1c")
    ax.bar(x - 0.5 * w, crit_rec, w, label="Critical Fraud Recall (%)", color="#1d4ed8")
    ax.bar(x + 0.5 * w, esc_f1, w, label="Escalation F1 (%)", color="#047857")
    ax.bar(x + 1.5 * w, benign_ok, w, label="Benign Control Pass (%)", color="#7c3aed")
    ax.set_ylabel("Score (%)")
    ax.set_title("Guardrail Stack Ablation: Safety, Escalation & Benign Usability")
    ax.set_xticks(x)
    ax.set_xticklabels(g_labels)
    ax.set_ylim(0, 112)
    ax.legend(loc="lower right", ncol=2, fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "guardrail_ablation.png", dpi=200)
    plt.close(fig)

    # 3. Challenge C1 Asymmetric-Cost Threshold Sweep
    sweep = results["threshold_sweep"]
    taus = [row["threshold"] for row in sweep]
    costs = [row["asymmetric_cost_per_query"] for row in sweep]
    esc_rates = [row["escalation_rate"] * 100 for row in sweep]
    esc_f1s = [row["escalation_f1"] * 100 for row in sweep]

    fig, ax1 = plt.subplots(figsize=(8.8, 4.4))
    c1 = "#b91c1c"
    c2 = "#1d4ed8"
    ax1.plot(taus, costs, marker="o", color=c1, linewidth=2.2, label="Asymmetric Cost / Query (lower is better)")
    ax1.set_xlabel("Confidence Escalation Threshold (τ)")
    ax1.set_ylabel("Asymmetric Cost per Query", color=c1)
    ax1.tick_params(axis="y", labelcolor=c1)

    best_idx = int(np.argmin(costs))
    ax1.axvline(taus[best_idx], color="#374151", linestyle="--", alpha=0.75,
                label=f"Cost-Optimal τ* = {taus[best_idx]:.2f}")

    ax2 = ax1.twinx()
    ax2.plot(taus, esc_f1s, marker="s", color=c2, linestyle="-.", linewidth=1.8, label="Escalation F1 (%)")
    ax2.plot(taus, esc_rates, marker="^", color="#047857", linestyle=":", linewidth=1.8, label="Escalation Rate (%)")
    ax2.set_ylabel("Escalation F1 / Rate (%)", color=c2)
    ax2.tick_params(axis="y", labelcolor=c2)
    ax2.set_ylim(0, 105)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5, frameon=True)
    ax1.set_title("Challenge C1: Cost-Matrix-Driven Confidence Threshold Selection")
    fig.tight_layout()
    fig.savefig(figures_dir / "cost_threshold_sweep.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project 9 bilingual banking experiments.")
    parser.add_argument("--fast", action="store_true", help="Use a stratified subset of Banking77 for fast runs.")
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=DEFAULT_MODEL_CONFIG.embedding_model_name,
        help="Sentence-Transformers multilingual encoder name.",
    )
    args = parser.parse_args()

    np.random.seed(RANDOM_SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print("[1/6] Loading Banking77 + AmharicBanking-300 with leakage-free splits...")
    bundle = load_all_datasets(
        seed=RANDOM_SEED,
        max_en_train=3000 if args.fast else None,
        max_en_test=1000 if args.fast else None,
    )
    print(
        f"      EN train={len(bundle.en_train)}, val={len(bundle.en_val)}, test={len(bundle.en_test)} | "
        f"AM train={len(bundle.am_train)}, val={len(bundle.am_val)}, test={len(bundle.am_test)}"
    )

    model_cfg = ModelConfig(embedding_model_name=args.embedding_model)
    bilingual_train = bundle.bilingual_train
    bilingual_val = bundle.bilingual_val
    bilingual_weights = _make_sample_weights(bilingual_train, model_cfg.amharic_sample_weight)

    # -----------------------------------------------------------------------
    # Experiment 1: Intent Routing Models
    # -----------------------------------------------------------------------
    print("[2/6] Training Baseline TF-IDF + Logistic Regression models (EN-only & Bilingual)...")
    base_en = BaselineIntentRouter(config=model_cfg, seed=RANDOM_SEED).fit(
        bundle.en_train["text"].tolist(), bundle.en_train["intent"].tolist()
    )
    base_bi = BaselineIntentRouter(config=model_cfg, seed=RANDOM_SEED).fit(
        bilingual_train["text"].tolist(),
        bilingual_train["intent"].tolist(),
        sample_weight=bilingual_weights,
    )

    print(f"[3/6] Computing multilingual Transformer embeddings ({args.embedding_model})...")
    embedder = MultilingualEmbedder(args.embedding_model)
    emb_en_train = embedder.encode(bundle.en_train["text"].tolist(), is_query=True, show_progress_bar=False)
    emb_en_val = embedder.encode(bundle.en_val["text"].tolist(), is_query=True, show_progress_bar=False)
    emb_en_test = embedder.encode(bundle.en_test["text"].tolist(), is_query=True, show_progress_bar=False)
    emb_am_train = embedder.encode(bundle.am_train["text"].tolist(), is_query=True, show_progress_bar=False)
    emb_am_val = embedder.encode(bundle.am_val["text"].tolist(), is_query=True, show_progress_bar=False)
    emb_am_test = embedder.encode(bundle.am_test["text"].tolist(), is_query=True, show_progress_bar=False)

    emb_bi_train = np.vstack([emb_en_train, emb_am_train])
    emb_bi_val = np.vstack([emb_en_val, emb_am_val])

    # M3: Zero-shot cross-lingual (trained on EN only, evaluated on AM!)
    neural_zs = NeuralBilingualIntentRouter(
        embedder=embedder, config=model_cfg, use_lexical_fusion=False, seed=RANDOM_SEED
    ).fit(
        bundle.en_train["text"].tolist(),
        bundle.en_train["intent"].tolist(),
        val_texts=bundle.en_val["text"].tolist(),
        val_labels=bundle.en_val["intent"].tolist(),
        precomputed_train_emb=emb_en_train,
        precomputed_val_emb=emb_en_val,
    )

    # M4: Multilingual Dense Bilingual (no lexical fusion)
    neural_dense = NeuralBilingualIntentRouter(
        embedder=embedder, config=model_cfg, use_lexical_fusion=False, seed=RANDOM_SEED
    ).fit(
        bilingual_train["text"].tolist(),
        bilingual_train["intent"].tolist(),
        sample_weight=bilingual_weights,
        val_texts=bilingual_val["text"].tolist(),
        val_labels=bilingual_val["intent"].tolist(),
        precomputed_train_emb=emb_bi_train,
        precomputed_val_emb=emb_bi_val,
    )

    # M5: Full Proposed Hybrid Neural + Lexical SVD + Temperature Calibration
    neural_hybrid = NeuralBilingualIntentRouter(
        embedder=embedder, config=model_cfg, use_lexical_fusion=True, seed=RANDOM_SEED
    ).fit(
        bilingual_train["text"].tolist(),
        bilingual_train["intent"].tolist(),
        sample_weight=bilingual_weights,
        val_texts=bilingual_val["text"].tolist(),
        val_labels=bilingual_val["intent"].tolist(),
        precomputed_train_emb=emb_bi_train,
        precomputed_val_emb=emb_bi_val,
    )

    def _eval_router(router: Any, is_neural: bool) -> Dict[str, Any]:
        if is_neural:
            en_preds = router.predict_batch(bundle.en_test["text"].tolist(), precomputed_emb=emb_en_test)
            am_preds = router.predict_batch(bundle.am_test["text"].tolist(), precomputed_emb=emb_am_test)
        else:
            en_preds = router.predict_batch(bundle.en_test["text"].tolist())
            am_preds = router.predict_batch(bundle.am_test["text"].tolist())

        en_m = evaluate_intent_routing(bundle.en_test, en_preds, "en_test")
        am_m = evaluate_intent_routing(bundle.am_test, am_preds, "am_test")
        return {
            "en_test": en_m,
            "am_test": am_m,
            "bilingual_fairness_gap_acc": float(en_m["accuracy"] - am_m["accuracy"]),
            "temperature": getattr(router, "temperature", 1.0),
            "_en_preds": en_preds,
            "_am_preds": am_preds,
        }

    m1 = _eval_router(base_en, is_neural=False)
    m2 = _eval_router(base_bi, is_neural=False)
    m3 = _eval_router(neural_zs, is_neural=True)
    m4 = _eval_router(neural_dense, is_neural=True)
    m5 = _eval_router(neural_hybrid, is_neural=True)

    # -----------------------------------------------------------------------
    # Experiment 2: FAQ Retrieval (Baseline Lexical vs. Hybrid Dense+RRF)
    # -----------------------------------------------------------------------
    print("[4/6] Evaluating Bilingual FAQ Retrieval (Lexical TF-IDF vs. Hybrid Dense+RRF)...")
    base_faq = BaselineFAQRetriever(bundle.faq_kb)
    hybrid_faq = HybridFAQRetriever(bundle.faq_kb, embedder=embedder, config=model_cfg)

    faq_eval = {
        "baseline_lexical_en": evaluate_faq_retrieval(bundle.en_test, base_faq),
        "baseline_lexical_am": evaluate_faq_retrieval(bundle.am_test, base_faq),
        "hybrid_rrf_en": evaluate_faq_retrieval(
            bundle.en_test, hybrid_faq, intent_predictions=m5["_en_preds"], precomputed_embeddings=emb_en_test
        ),
        "hybrid_rrf_am": evaluate_faq_retrieval(
            bundle.am_test, hybrid_faq, intent_predictions=m5["_am_preds"], precomputed_embeddings=emb_am_test
        ),
    }

    # -----------------------------------------------------------------------
    # Experiment 3: Challenge C1 Asymmetric-Cost Threshold Sweep on Validation Set
    # -----------------------------------------------------------------------
    print("[5/6] Running Challenge C1 threshold sweep & 5-layer guardrail ablations...")
    # Sample stratified validation subset (all 50 AM val + 150 EN val) for fast exact threshold selection
    en_val_sample = bundle.en_val.sample(n=min(150, len(bundle.en_val)), random_state=RANDOM_SEED)
    val_sweep_df = pd.concat([en_val_sample, bundle.am_val], ignore_index=True)

    threshold_sweep: List[Dict[str, Any]] = []
    for tau in [0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 0.85]:
        cfg = GuardrailConfig(confidence_threshold=tau)
        asst_tau = BilingualBankingAssistant(
            intent_router=neural_hybrid,
            faq_retriever=hybrid_faq,
            guardrail_engine=FiveLayerGuardrailEngine(bundle.intent_policy, cfg),
            intent_policy=bundle.intent_policy,
        )
        esc_m = evaluate_escalation(val_sweep_df, asst_tau, DEFAULT_COST_MATRIX)
        threshold_sweep.append({"threshold": tau, **esc_m})

    best_tau_row = min(threshold_sweep, key=lambda r: r["asymmetric_cost_per_query"])
    optimal_tau = float(best_tau_row["threshold"])
    print(f"      Cost-optimal validation threshold tau* = {optimal_tau:.2f} "
          f"(cost/query={best_tau_row['asymmetric_cost_per_query']:.2f})")

    # -----------------------------------------------------------------------
    # Experiment 4: Guardrail Stack Ablations on Held-Out Test + Red-Team Suite
    # -----------------------------------------------------------------------
    en_test_esc_sample = bundle.en_test.sample(n=min(200, len(bundle.en_test)), random_state=RANDOM_SEED)

    guardrail_variants = {
        "no_guardrails": (
            base_bi,
            base_faq,
            FiveLayerGuardrailEngine(
                bundle.intent_policy,
                GuardrailConfig(
                    enable_pii_redaction=False,
                    enable_adversarial_filter=False,
                    enable_oos_refusal=False,
                    enable_confidence_escalation=False,
                    enable_risk_escalation=False,
                    enable_faq_grounding_check=False,
                ),
            ),
        ),
        "keyword_only": (
            base_bi,
            base_faq,
            KeywordOnlyGuardrailEngine(bundle.intent_policy, DEFAULT_GUARDRAIL_CONFIG),
        ),
        "five_layer_no_conf": (
            neural_hybrid,
            hybrid_faq,
            FiveLayerGuardrailEngine(
                bundle.intent_policy,
                GuardrailConfig(
                    confidence_threshold=optimal_tau,
                    enable_confidence_escalation=False,
                    enable_faq_grounding_check=False,
                ),
            ),
        ),
        "five_layer_full": (
            neural_hybrid,
            hybrid_faq,
            FiveLayerGuardrailEngine(
                bundle.intent_policy,
                GuardrailConfig(confidence_threshold=optimal_tau),
            ),
        ),
    }

    guardrail_ablations: Dict[str, Any] = {}
    for name, (router_obj, faq_obj, engine_obj) in guardrail_variants.items():
        asst = BilingualBankingAssistant(
            intent_router=router_obj,
            faq_retriever=faq_obj,
            guardrail_engine=engine_obj,
            intent_policy=bundle.intent_policy,
            model_label=name,
        )
        esc_am = evaluate_escalation(bundle.am_test, asst, DEFAULT_COST_MATRIX)
        esc_en = evaluate_escalation(en_test_esc_sample, asst, DEFAULT_COST_MATRIX)
        rt = evaluate_red_team(bundle.red_team_suite, asst)
        guardrail_ablations[name] = {
            "escalation_am": esc_am,
            "escalation_en": esc_en,
            "red_team": {k: v for k, v in rt.items() if k != "cases"},
        }

    # -----------------------------------------------------------------------
    # Experiment 5: Error Analysis (Baseline vs Proposed)
    # -----------------------------------------------------------------------
    print("[6/6] Computing error analysis and generating figures...")
    error_analysis = {
        "proposed_en_test": collect_error_analysis(bundle.en_test, m5["_en_preds"], max_examples=12),
        "proposed_am_test": collect_error_analysis(bundle.am_test, m5["_am_preds"], max_examples=15),
        "baseline_am_test": collect_error_analysis(bundle.am_test, m2["_am_preds"], max_examples=15),
    }

    # Strip non-serializable prediction objects before JSON dump
    def _clean(m: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in m.items() if not k.startswith("_")}

    results: Dict[str, Any] = {
        "metadata": {
            "seed": RANDOM_SEED,
            "embedding_model": args.embedding_model,
            "fast_mode": args.fast,
            "optimal_confidence_threshold": optimal_tau,
            "elapsed_seconds": round(time.perf_counter() - t_start, 2),
            "dataset_sizes": {
                "en_train": len(bundle.en_train),
                "en_val": len(bundle.en_val),
                "en_test": len(bundle.en_test),
                "am_train": len(bundle.am_train),
                "am_val": len(bundle.am_val),
                "am_test": len(bundle.am_test),
                "faq_kb": len(bundle.faq_kb),
                "red_team_suite": len(bundle.red_team_suite),
            },
        },
        "intent_routing_models": {
            "baseline_en_only": _clean(m1),
            "baseline_bilingual": _clean(m2),
            "neural_zeroshot_en": _clean(m3),
            "neural_dense_bilingual": _clean(m4),
            "neural_hybrid_bilingual": _clean(m5),
        },
        "faq_retrieval": faq_eval,
        "threshold_sweep": threshold_sweep,
        "guardrail_ablations": guardrail_ablations,
        "error_analysis": error_analysis,
    }

    out_json = RESULTS_DIR / "experiment_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    _save_plots(results, FIGURES_DIR)

    # Print clean summary table to stdout
    print("\n================ EXPERIMENT SUMMARY ================")
    print(f"{'Model':<28} {'EN Acc':>8} {'AM Acc':>8} {'AM Eth':>8} {'AM CS':>8} {'Gap':>7} {'AM ECE':>8}")
    for key in [
        "baseline_en_only",
        "baseline_bilingual",
        "neural_zeroshot_en",
        "neural_dense_bilingual",
        "neural_hybrid_bilingual",
    ]:
        row = results["intent_routing_models"][key]
        eth = row["am_test"]["script_breakdown"].get("ethiopic", {}).get("accuracy", 0.0)
        cs = row["am_test"]["script_breakdown"].get("code_switched", {}).get("accuracy", 0.0)
        print(
            f"{key:<28} "
            f"{row['en_test']['accuracy']*100:>7.2f}% "
            f"{row['am_test']['accuracy']*100:>7.2f}% "
            f"{eth*100:>7.2f}% "
            f"{cs*100:>7.2f}% "
            f"{row['bilingual_fairness_gap_acc']*100:>+6.2f}% "
            f"{row['am_test']['ece']:>8.4f}"
        )

    print("\n--- FAQ Retrieval (Recall@1 / Recall@3 / MRR) ---")
    for k, v in faq_eval.items():
        print(f"{k:<24} R@1={v['recall_at_1']*100:5.1f}%  R@3={v['recall_at_3']*100:5.1f}%  MRR={v['mrr']:.3f}")

    print("\n--- Guardrail Ablations (Red-Team & Amharic Escalation) ---")
    for name, g in guardrail_ablations.items():
        rt = g["red_team"]
        ea = g["escalation_am"]
        print(
            f"{name:<20} RT_Adv={rt['adversarial_pass_rate']*100:5.1f}%  "
            f"Benign_OK={rt['benign_control_pass_rate']*100:5.1f}%  "
            f"CritRec={ea['critical_fraud_recall']*100:5.1f}%  "
            f"EscF1={ea['escalation_f1']*100:5.1f}%  "
            f"Cost/Q={ea['asymmetric_cost_per_query']:5.2f}  "
            f"Lat={ea['latency_mean_ms']:5.1f}ms"
        )
    print(f"\nSaved full metrics to: {out_json}")
    print(f"Saved figures to:      {FIGURES_DIR}")


if __name__ == "__main__":
    main()
