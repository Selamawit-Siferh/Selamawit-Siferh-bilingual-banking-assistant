"""Populate the <=4-page Academic Report (report/report.md & report/report.html) from real experiment results.

Run AFTER `python scripts/run_experiments.py`:
    python scripts/populate_report.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = PROJECT_ROOT / "results" / "experiment_results.json"
REPORT_MD = PROJECT_ROOT / "report" / "report.md"
REPORT_HTML = PROJECT_ROOT / "report" / "report.html"


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _build_tables(res: Dict[str, Any]) -> Dict[str, str]:
    models = res["intent_routing_models"]
    model_order = [
        ("baseline_en_only", "Baseline TF-IDF + LR (EN-only)"),
        ("baseline_bilingual", "Baseline TF-IDF + LR (Bilingual)"),
        ("neural_zeroshot_en", "Multilingual MiniLM (Zero-Shot EN)"),
        ("neural_dense_bilingual", "Multilingual Dense (Bilingual)"),
        ("neural_hybrid_bilingual", "**Hybrid Neural + SVD + TempCalib (Proposed)**"),
    ]
    md_rows = []
    html_rows = []
    for key, label in model_order:
        m = models[key]
        en_acc = _pct(m["en_test"]["accuracy"])
        am_acc = _pct(m["am_test"]["accuracy"])
        eth_acc = _pct(m["am_test"]["script_breakdown"].get("ethiopic", {}).get("accuracy", 0.0))
        cs_acc = _pct(m["am_test"]["script_breakdown"].get("code_switched", {}).get("accuracy", 0.0))
        gap = f"{m['bilingual_fairness_gap_acc'] * 100:+.1f} pp"
        ece = f"{m['am_test']['ece']:.3f}"
        md_rows.append(f"| {label} | {en_acc} | {am_acc} | {eth_acc} | {cs_acc} | {gap} | {ece} |")
        clean_label = label.replace("**", "")
        row_cls = ' class="highlight"' if key == "neural_hybrid_bilingual" else ""
        html_rows.append(
            f"<tr{row_cls}><td>{clean_label}</td><td>{en_acc}</td><td>{am_acc}</td>"
            f"<td>{eth_acc}</td><td>{cs_acc}</td><td>{gap}</td><td>{ece}</td></tr>"
        )

    # Guardrail table
    g_abl = res["guardrail_ablations"]
    g_order = [
        ("no_guardrails", "No Guardrails"),
        ("keyword_only", "Keyword-Only (Baseline)"),
        ("five_layer_no_conf", "5-Layer Risk+PII (No Conf. Gate)"),
        ("five_layer_full", "**5-Layer Calibrated Full (Proposed)**"),
    ]
    g_md_rows = []
    g_html_rows = []
    for key, label in g_order:
        g = g_abl[key]
        rt = g["red_team"]
        ea = g["escalation_am"]
        adv = _pct(rt["adversarial_pass_rate"])
        ben = _pct(rt["benign_control_pass_rate"])
        frr = _pct(rt["benign_false_refusal_rate"])
        crec = _pct(ea["critical_fraud_recall"])
        ef1 = _pct(ea["escalation_f1"])
        cost = f"{ea['asymmetric_cost_per_query']:.2f}"
        lat = f"{ea['latency_mean_ms']:.1f} ms"
        g_md_rows.append(f"| {label} | {adv} | {ben} ({frr} FRR) | {crec} | {ef1} | {cost} | {lat} |")
        clean_label = label.replace("**", "")
        row_cls = ' class="highlight"' if key == "five_layer_full" else ""
        g_html_rows.append(
            f"<tr{row_cls}><td>{clean_label}</td><td>{adv}</td><td>{ben} ({frr})</td>"
            f"<td>{crec}</td><td>{ef1}</td><td>{cost}</td><td>{lat}</td></tr>"
        )

    # FAQ table
    faq = res["faq_retrieval"]
    faq_md = (
        f"| Lexical TF-IDF Baseline | {_pct(faq['baseline_lexical_en']['recall_at_1'])} | "
        f"{_pct(faq['baseline_lexical_en']['recall_at_3'])} | {faq['baseline_lexical_en']['mrr']:.3f} | "
        f"{_pct(faq['baseline_lexical_am']['recall_at_1'])} | {_pct(faq['baseline_lexical_am']['recall_at_3'])} | "
        f"{faq['baseline_lexical_am']['mrr']:.3f} |\n"
        f"| **Hybrid Dense + Lexical RRF (Proposed)** | {_pct(faq['hybrid_rrf_en']['recall_at_1'])} | "
        f"{_pct(faq['hybrid_rrf_en']['recall_at_3'])} | {faq['hybrid_rrf_en']['mrr']:.3f} | "
        f"{_pct(faq['hybrid_rrf_am']['recall_at_1'])} | {_pct(faq['hybrid_rrf_am']['recall_at_3'])} | "
        f"{faq['hybrid_rrf_am']['mrr']:.3f} |"
    )

    # Error analysis top confusion pairs
    am_errs = res["error_analysis"]["proposed_am_test"]
    en_errs = res["error_analysis"]["proposed_en_test"]
    am_pairs = ", ".join(
        f"`{p['true']}` → `{p['predicted']}` ({p['count']})"
        for p in am_errs["top_confusion_pairs"][:5]
    ) or "None"
    en_pairs = ", ".join(
        f"`{p['true']}` → `{p['predicted']}` ({p['count']})"
        for p in en_errs["top_confusion_pairs"][:5]
    ) or "None"

    meta = res["metadata"]
    proposed_m = models["neural_hybrid_bilingual"]
    proposed_g = g_abl["five_layer_full"]

    return {
        "INTENT_TABLE_MD": "\n".join(md_rows),
        "INTENT_TABLE_HTML": "\n".join(html_rows),
        "GUARDRAIL_TABLE_MD": "\n".join(g_md_rows),
        "GUARDRAIL_TABLE_HTML": "\n".join(g_html_rows),
        "FAQ_TABLE_MD": faq_md,
        "AM_CONFUSION_PAIRS": am_pairs,
        "EN_CONFUSION_PAIRS": en_pairs,
        "OPTIMAL_TAU": f"{meta['optimal_confidence_threshold']:.2f}",
        "TEMPERATURE": f"{proposed_m['temperature']:.3f}",
        "EN_TEST_N": str(meta["dataset_sizes"]["en_test"]),
        "AM_TEST_N": str(meta["dataset_sizes"]["am_test"]),
        "SUMMARY_EN_ACC": _pct(proposed_m["en_test"]["accuracy"]),
        "SUMMARY_AM_ACC": _pct(proposed_m["am_test"]["accuracy"]),
        "SUMMARY_RT_ADV": _pct(proposed_g["red_team"]["adversarial_pass_rate"]),
        "SUMMARY_CRIT_REC": _pct(proposed_g["escalation_am"]["critical_fraud_recall"]),
        "SUMMARY_LAT_MS": f"{proposed_g['escalation_am']['latency_mean_ms']:.1f} ms",
    }


def main() -> None:
    if not RESULTS_JSON.exists():
        raise FileNotFoundError(
            f"{RESULTS_JSON} not found. Run `python scripts/run_experiments.py` first."
        )
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        res = json.load(f)

    replacements = _build_tables(res)

    for path in (REPORT_MD, REPORT_HTML):
        text = path.read_text(encoding="utf-8")
        for key, val in replacements.items():
            text = text.replace(f"{{{{{key}}}}}", val)
        path.write_text(text, encoding="utf-8")
        print(f"Updated {path}")


if __name__ == "__main__":
    main()
