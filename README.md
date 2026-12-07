# Project 9 — Bilingual Banking Assistant with Guardrails (Amharic–English)

> **Course:** Selected Topics in Artificial Intelligence (MSc) — *AI in Financial Services*  
> **Institution:** School of Information Technology and Engineering, Addis Ababa University  
> **Instructor:** Natnael Argaw (PhD)  
> **Industry Precedents:** Bank of America Erica · Klarna AI Assistant · Kifiya (Ethiopia)

---

## Overview

This repository implements an end-to-end **Amharic–English Bilingual Banking Assistant with Guardrails** combining:

1. **Curated & Documented Amharic Dataset (`AmharicBanking-300`)**: 300 idiomatic Amharic (75% Ethiopic/Ge'ez script + 25% Romanized/code-switched *"Amharlish"*) customer support utterances mapped 1-to-1 onto 25 core **Banking77** intents across 4 operational risk tiers, accompanied by a full Gebru et al. Datasheet (`data/amharic_banking/DATASHEET.md`).
2. **Leakage-Free Bilingual Intent Routing**:
   - **Honest Simple Baseline**: Word + Character (`char_wb` 2–5) TF-IDF + L2 Logistic Regression.
   - **Proposed State-of-the-Art Model**: Multilingual Sentence-Transformer (`paraphrase-multilingual-MiniLM-L12-v2`) fused with SVD-projected character/word n-grams (to handle code-switched Amharlish morphology) + **post-hoc Temperature Scaling** calibrated on a held-out validation set.
3. **Grounded Bilingual FAQ Retrieval**: 30-entry English/Amharic banking FAQ knowledge base (`data/faq_kb.json`) with **Hybrid Dense + Lexical Reciprocal Rank Fusion (RRF)** and intent-aware grounding citations (`FAQ-001`–`FAQ-030`).
4. **5-Layer Bilingual Guardrail & Cost-Sensitive Escalation Engine (`src/guardrails.py`)**:
   - **Layer 1 (Privacy / C6)**: Automatic PII & credential redaction (Luhn card PANs, Ethiopian phone numbers `+251`/`09`/`07`, account numbers, PINs/OTPs, emails) before routing or logging.
   - **Layer 2 (Adversarial Defense / C2)**: English, Amharic, and code-switched prompt-injection, jailbreak, AML structuring, and KYC-bypass blocking.
   - **Layer 3 (Scope & Hallucination Control)**: Refusal of unlicensed investment/crypto/tax/medical advice, non-banking queries, and unauthenticated live-balance/loan-approval baits.
   - **Layer 4 (Asymmetric-Cost Escalation / C1 & C4)**: Mandatory escalation for `critical` and `high` risk intents, urgent missing-money failsafe, explicit human-agent requests, and validation-tuned calibrated confidence/margin/FAQ-grounding thresholds.
   - **Layer 5 (Output Verification & Auditability / C5)**: Output PII scrubbing, language-matched responses, FAQ source citations, and structured JSON audit logs.
5. **Bilingual Red-Team Suite (`data/red_team_suite.json`)**: 60 adversarial + benign-control evaluation cases spanning English, Ethiopic Amharic, and code-switched Amharic.

---

## Repository Structure

```text
bilingual-banking-assistant/
├── app.py                              # Streamlit live demo UI (for 5-minute demo)
├── cli_demo.py                         # Interactive terminal demo
├── requirements.txt
├── data/
│   ├── amharic_banking/
│   │   ├── amharic_banking_dataset.jsonl  # AmharicBanking-300 curated dataset
│   │   ├── DATASHEET.md                   # Gebru et al. dataset documentation
│   │   └── intent_risk_policy.json        # 77-intent risk tiers & escalation rules
│   ├── faq_kb.json                        # 30 bilingual (EN/AM) banking FAQs
│   └── red_team_suite.json                # 60 bilingual red-team & benign-control tests
├── src/
│   ├── config.py                       # Fixed seed (42), paths, CostMatrix (C1), thresholds
│   ├── language_utils.py               # Ethiopic homophone normalizer & script detector
│   ├── data_loader.py                  # Banking77 + AmharicBanking-300 leakage-free loader
│   ├── baseline_model.py               # Word+Char TF-IDF + LR & lexical FAQ retriever
│   ├── neural_model.py                 # Multilingual Transformer + SVD + TempCalib + Hybrid RRF
│   ├── guardrails.py                   # 5-Layer Guardrail Engine + KeywordOnly baseline
│   ├── assistant.py                    # End-to-end orchestrator + structured audit trail
│   └── evaluation.py                   # Intent, Fairness Gap, ECE, Escalation Cost, Red-Team, Latency
├── scripts/
│   ├── validate_dataset.py             # Automated schema & zero-leakage validator
│   └── run_experiments.py              # Reproducible benchmark, ablations, & figure generator
├── tests/
│   ├── test_dataset.py
│   ├── test_guardrails.py
│   └── test_assistant.py
├── results/
│   ├── experiment_results.json         # Generated metrics & error analysis
│   └── figures/                        # Generated PNG plots for the report
├── report/
│   ├── report.md                       # <=4-page academic report + Model Card
│   └── report.html                     # Print-ready 4-page HTML/PDF report
└── docs/
    └── DEMO_SCRIPT.md                  # Timed 5-minute live demo walkthrough
```

---

## Setup & Reproduction Instructions

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Validate Dataset & Run Unit Tests
```bash
python scripts/validate_dataset.py
pytest -v
```

### 3. Run Full Reproducible Experiments (Fixed Seed = 42)
Downloads `PolyAI/banking77` (cached locally in `data/cache/`), trains all 5 intent-routing models, evaluates lexical vs. hybrid FAQ retrieval, runs the Challenge C1 cost-threshold sweep, runs all 4 guardrail ablations on test + 60-case bilingual red-team suite, and generates `results/experiment_results.json` and `results/figures/*.png`:

```bash
python scripts/run_experiments.py
```
*(For a quick smoke test on a stratified subset of Banking77, pass `--fast`.)*

### 4. Launch the 5-Minute Live Demo
```bash
streamlit run app.py
```
Or run the terminal interactive demo:
```bash
python cli_demo.py          # Neural Bilingual Hybrid
python cli_demo.py --baseline  # Fast TF-IDF Baseline
```

---

## Reproducibility & Academic Integrity
- All random splits, vectorizers, SVD projections, and classifiers use fixed `RANDOM_SEED = 42`.
- Train/validation/test splits are verified leakage-free (`verify_no_split_leakage`).
- External datasets and pretrained libraries cited: **Banking77** (Casanueva et al., 2020), **Sentence-Transformers / `paraphrase-multilingual-MiniLM-L12-v2`** (Reimers & Gurevych, 2020), **scikit-learn**, **HuggingFace Datasets**, **Streamlit**.
