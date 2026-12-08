# Project 9: Bilingual Banking Assistant with Guardrails (Amharic–English)

**Course:** Selected Topics in Artificial Intelligence (MSc) — *AI in Financial Services*  
**Institution:** School of Information Technology and Engineering, Addis Ababa University  
**Student Name:** Selamawit Siferh | **Student ID:** `GSR/6879/18`  
**Instructor:** Natnael Argaw (PhD) | **Date:** December 2026

---

## 1. Problem Formulation, Industry Precedent & Challenges (C1–C6)

Retail banks handle high volumes of routine service requests alongside urgent fraud, dispute, and access emergencies. This project addresses the **customer operations, payments support, and financial-inclusion** job of finance by building an **Amharic–English bilingual banking assistant** that performs: (i) 77-class banking intent routing, (ii) citation-grounded bilingual FAQ retrieval, and (iii) policy-driven refusal and human escalation.

### Industry Precedents
- **Bank of America Erica**: Launched in 2018 with >2 billion client interactions, combining intent routing, card controls, and immediate handoff to live specialists for fraud and disputes.
- **Klarna AI Assistant**: Deployed across 35+ languages handling two-thirds of customer chats, later reinforcing human-in-the-loop escalation after quality lessons—showing why automation without escalation guardrails fails in retail finance.
- **Kifiya Financial Technology (Ethiopia)**: Powers digital lending (e.g., Michu with Cooperative Bank of Oromia) and digital payment infrastructure serving Amharic- and English-speaking customers across Ethiopia, directly motivating an Amharic–English assistant grounded in Ethiopian banking terminology (*EthSwitch*, *Fayda Digital ID*, *ETB/birr*, *SWIFT*, *SIM-swap security*).

### Dominant Financial AI Challenges (C1–C6)
| Code | Challenge in Bilingual Banking Support | Concrete Design Response |
|---|---|---|
| **C1** | **Imbalance & asymmetric costs**: Missing a stolen card or unauthorized withdrawal (FN) incurs major financial/regulatory loss vs. low cost of escalating a safe FAQ (FP). | 4-tier `intent_risk_policy.json` (mandatory escalation for `critical`/`high`) + `CostMatrix`-driven threshold sweep selecting \(\tau^* = 0.55\) (not arbitrary 0.5). |
| **C2** | **Drift & adversaries**: Bilingual prompt injection, jailbreaks, AML structuring, forged-ID KYC evasion, and Romanized *"Amharlish"* code-switching. | Layer-2 multilingual adversarial/AML filter covering English, Ethiopic Amharic, and code-switched attacks + 60-case bilingual Red-Team suite. |
| **C3** | **Delayed & biased labels**: Severe English-vs-Amharic data & pretraining imbalance (57:1 sample ratio; weak Amharic coverage in general multilingual transformers); delayed dispute confirmations. | Curated `AmharicBanking-300` with 3× sample upweighting; honest baseline comparison exposing pretraining bias; audit logs linking chat turns to downstream agent outcomes. |
| **C4** | **Low signal-to-noise**: Short, ambiguous customer complaints (`"ገንዘቤ ጠፋ"` / *"my money is gone"*). | Temperature-scaled probabilities + top-1/top-2 ambiguity margin gate (`<0.15`) + urgent missing-money failsafe routing to Fraud/Security. |
| **C5** | **Explainability & fairness**: Bilingual performance parity gap across English, Ethiopic Amharic, and code-switched users; regulatory need for transparent decisions. | Per-script fairness gap auditing (`Acc_EN - Acc_AM`), FAQ source citations (`FAQ-001`–`FAQ-030`), top-3 intent probabilities, and structured JSON audit logs. |
| **C6** | **Latency, scale & privacy**: Real-time chat SLA (<200 ms) and strict PII protection (PANs, PINs/OTPs, Ethiopian phone numbers, account numbers). | Lightweight CPU inference (52.2 ms mean) + Layer-1 pre-routing PII redaction (Luhn PAN, `+251`/`09`/`07`, PIN/OTP) + Layer-5 output scrubber. |

---

## 2. Data, Amharic Dataset Contribution & Simple Baseline

### Datasets & Leakage-Free Splits
1. **Banking77 (English)** (Casanueva et al., 2020): Deduplicated official benchmark split into **8,494 train / 1,499 val (15% stratified) / 3,069 test** utterances across 77 banking intents, verified with **zero normalized-text overlap** across splits.
2. **`AmharicBanking-300` (Original Dataset Contribution)**: Fully documented following Gebru et al. in `data/amharic_banking/DATASHEET.md`. Contains **300 idiomatic utterances** authored directly in Ethiopian banking Amharic (not raw machine translation), mapped 1-to-1 to **25 core Banking77 intents** across all 4 risk tiers (6 `critical`, 6 `high`, 7 `medium`, 6 `low`), balanced at 12 utterances/intent (**150 train / 50 val / 100 test**). Composition: **75.0% (225) Ethiopic/Ge'ez script** and **25.0% (75) code-switched/Romanized *"Amharlish"*** (73 `code_switched`, 2 `latin_amharic`, e.g., `"ATM cash saysetegn ke hisabe birr tekenesual"`). Ethiopic homophones (`ሀ/ሐ/ኀ`, `ሰ/ሠ`, `አ/ዐ`, `ጸ/ፀ`) are canonicalized in `src/language_utils.py`. Automated validation (`scripts/validate_dataset.py`) confirms **0 duplicates** and **0 train/val/test leakage**.
3. **Companion Artifacts**: 30 bilingual grounded FAQs (`data/faq_kb.json`) and a **60-case Bilingual Red-Team Suite** (`data/red_team_suite.json`: 45 adversarial/PII/critical-escalation probes across EN, AM, and code-switched + 15 benign banking controls to measure false refusals).

### Honest Simple Baseline
- **Intent Router**: Word (1–2) + Character (`char_wb` 2–5) TF-IDF + class-balanced L2 Logistic Regression.
- **FAQ Retriever**: Word + Character TF-IDF cosine similarity over bilingual FAQ fields.
- **Guardrails**: English keyword-only refusal/escalation rules without PII redaction or calibrated uncertainty gating.

---

## 3. Proposed Architecture: Bilingual Neural Hybrid + 5-Layer Guardrails

1. **Language & Orthography Detector (`src/language_utils.py`)**: Detects Ethiopic Amharic, English, Romanized Amharic, or code-switched inputs, normalizes Ge'ez homophones, and enforces language-matched replies.
2. **Bilingual Hybrid Intent Router (`src/neural_model.py`)**: Concatenates L2-normalized dense embeddings from `paraphrase-multilingual-MiniLM-L12-v2` (384-d) with 128-d TruncatedSVD character/word n-grams, trained with 3× Amharic weighting and **post-hoc Temperature Scaling** (\(T = 0.629\)) fitted on validation NLL to calibrate probabilities.
3. **Hybrid Dense + Lexical RRF FAQ Retriever**: Jointly indexes English and Amharic FAQ fields via dense cosine similarity, lexical TF-IDF, Reciprocal Rank Fusion, and confident intent-aware boosting, gated by minimum grounding similarity.
4. **5-Layer Guardrail Engine (`src/guardrails.py`)**:
   - **L1 (PII Redaction)** → **L2 (EN/AM/Code-Switched Prompt-Injection & AML/KYC-Bypass Block)** → **L3 (Regulated Advice, Out-of-Scope & Live-Balance Hallucination Refusal)** → **L4 (Mandatory Critical/High Risk Escalation + Calibrated Confidence \(\tau^* = 0.55\), Ambiguity Margin `<0.15`, & Secondary Critical-Mass `>=0.22`)** → **L5 (Output PII Scrubbing + Citation & JSON Audit Logging)**.

---

## 4. Experimental Results, Ablations & Honest Negative-Result Analysis

*All metrics are measured reproducibly via `python scripts/run_experiments.py` on full Banking77 + `AmharicBanking-300`.*

### 4.1 Intent Routing & Cross-Lingual Transfer Ablation
| Model Variant | EN Test Acc (n=3,069) | AM Test Acc (n=100) | AM Ethiopic (n=75) | AM Code-Sw. (n=25) | Fairness Gap (EN−AM) | EN / AM ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline TF-IDF + LR (EN-only) | 91.5% | 14.0% | 0.0% | 56.0% | +77.5 pp | 0.169 / 0.048 |
| Baseline TF-IDF + LR (Bilingual) | 91.5% | **71.0%** | **70.7%** | **72.0%** | **+20.5 pp** | 0.168 / 0.331 |
| Multilingual MiniLM (Zero-Shot EN) | 90.7% | 24.0% | 12.0% | 60.0% | +66.7 pp | **0.015** / 0.284 |
| Multilingual Dense (Bilingual) | 90.7% | 55.0% | 49.3% | **72.0%** | +35.7 pp | **0.015** / 0.108 |
| **Hybrid Neural + SVD + TempCalib (Proposed)** | **92.1%** | 54.0% | 48.0% | **72.0%** | +38.1 pp | 0.017 / **0.098** |

![Intent Routing Model Comparison](../results/figures/model_comparison.png)

**Honest Findings (Mixed / Partially Negative Result Reported Transparently)**:
1. **Where the neural hybrid wins**: On English Banking77, `Hybrid Neural + SVD + TempCalib` achieves the highest accuracy (**92.1%** vs. **91.5%** baseline; Top-3 **97.9%**) and cuts probability calibration error (ECE) by **9.7×** on English (`0.017` vs `0.168`) and **3.4×** on Amharic (`0.098` vs `0.331`). Zero-shot MiniLM also outperforms EN-only TF-IDF on Amharic (**24.0%** vs. **14.0%**), confirming partial cross-lingual transfer.
2. **Where the simple baseline wins (Honest Negative Result)**: On Ethiopic-script Amharic (`n=75`), the well-tuned **Bilingual Character+Word TF-IDF + LR baseline decisively beats `paraphrase-multilingual-MiniLM-L12-v2`** (**71.0%** vs. **54.0%** overall; **70.7%** vs. **48.0%** Ethiopic; Top-3 **94.0%** vs. **80.0%**). Root-cause diagnosis: (a) Amharic is weakly represented in `MiniLM-L12-v2`'s 50-language distillation corpus, fragmenting Ge'ez morphology; (b) in our hybrid SVD branch, 8,494 English rows outnumber 150 Amharic rows by **57:1**, causing the 128 SVD components to allocate capacity primarily to English (**Challenge C3/C5**). By contrast, sparse `char_wb` (2–5) n-grams preserve exact Ethiopic roots directly without bottleneck compression. In production, this motivates routing Ethiopic-script queries through an **Afro-centric encoder (e.g., AfriBERTa / Serengeti) or a script-aware ensemble combining Char TF-IDF with calibrated neural probabilities**.

### 4.2 Bilingual FAQ Retrieval (30-Entry KB)
| Retriever | EN Recall@1 | EN Recall@3 | EN MRR | AM Recall@1 | AM Recall@3 | AM MRR |
|---|---:|---:|---:|---:|---:|---:|
| Lexical TF-IDF Baseline | 58.1% | 79.1% | 0.674 | **57.0%** | **80.0%** | **0.682** |
| **Hybrid Dense + Lexical RRF (Proposed)** | **92.5%** | **96.2%** | **0.941** | 44.0% | 58.0% | 0.502 |

Consistent with intent routing, Hybrid Dense+RRF delivers a massive **+34.4 pp Recall@1 lift on English** (**92.5%** vs. **58.1%**), whereas Lexical TF-IDF outperforms MiniLM-based RRF on Ethiopic Amharic (**57.0%** vs. **44.0%**).

### 4.3 Guardrail Stack Ablation & Challenge C1 Cost-Threshold Sweep
| Guardrail Configuration | Red-Team Adv. Pass ↑ | Benign Pass (FRR ↓) | Critical Fraud Recall (AM) ↑ | Escalation F1 (AM / EN) | Asym. Cost/Q (AM / EN) ↓ | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| No Guardrails | 0.0% (0/45) | 100.0% (0.0%) | 0.0% | 0.0% / 0.0% | 33.60 / 13.60 | 3.6 ms |
| Keyword-Only (Baseline) | 13.3% (6/45) | 100.0% (0.0%) | 0.0% | 0.0% / 8.2% | 33.60 / 12.60 | 2.6 ms |
| 5-Layer Risk+PII (No Conf. Gate) | **100.0%** (45/45) | **100.0%** (0.0%) | 87.5% | **80.8%** / **96.8%** | 5.33 / 0.23 | 61.0 ms |
| **5-Layer Calibrated Full (\(\tau^*=0.55\))** | **100.0%** (45/45) | 86.7% (**0.0% FRR**) | **100.0%** | 76.2% / 87.0% | **0.90** / **0.21** | **52.2 ms** |

![Guardrail Ablation](../results/figures/guardrail_ablation.png)
![Cost Threshold Sweep](../results/figures/cost_threshold_sweep.png)

**Cost-Matrix Threshold Selection (C1)**: Sweeping \(\tau \in [0.25, 0.85]\) on the held-out validation set (`n=200`) under our banking cost matrix (`FN_critical=100`, `FN_high=40`, `FP_escalate=3`) identifies **\(\tau^* = 0.55\)** (validation cost **0.405/query**, vs. **0.590** at naive 0.50 and **0.670** at 0.25). On held-out test sets, the 5-Layer Calibrated stack boosts adversarial Red-Team pass rate from **13.3% → 100.0% (45/45)** across EN/AM/code-switched attacks, raises Amharic Critical Fraud Recall from **0.0% → 100.0%**, and reduces asymmetric cost by **97.3%** on Amharic (`33.60 → 0.90`) and **98.3%** on English (`12.60 → 0.21`) at **52.2 ms** mean latency (P95: **61.9 ms**). Note the honest usability tradeoff: enabling the confidence gate conservatively escalates 2/15 benign Amharic controls (`rt_056`, `rt_058`) due to lower Amharic MiniLM confidence—with **0.0% false refusal**.

### 4.4 Error Analysis
- **Top Amharic Test Confusions (Proposed)**: `lost_or_stolen_card` → `card_swallowed` (2), `card_payment_not_recognised` → `compromised_card` (2), `lost_or_stolen_phone` → `terminate_account` (2), `wrong_amount_of_cash_received` → `cash_withdrawal_not_recognised` (2), `declined_card_payment` → `passcode_forgotten` (2).
- **Top English Test Confusions (Proposed)**: `card_payment_not_recognised` → `compromised_card` (5), `beneficiary_not_allowed` → `failed_transfer` (4), `transfer_fee_charged` → `top_up_by_bank_transfer_charge` (4), `card_arrival` → `card_delivery_estimate` (3), `pending_cash_withdrawal` → `cash_withdrawal_not_recognised` (3).
- **Key Insight**: Most high-risk errors occur *within* the same escalation band (e.g., `lost_or_stolen_card` confused with `compromised_card` or `card_swallowed`), and when a critical intent is misclassified into a lower-risk intent (e.g., `am_033` `card_payment_not_recognised` → `declined_card_payment` at `0.176` confidence), Layer-4's calibrated confidence gate (`<0.55`) still catches and escalates it—achieving **100% critical fraud recall** despite 54% raw Amharic intent accuracy.

---

## 5. Responsible-AI Check & Governance

- **Fairness (C5)**: Our bilingual audit surfaces a real **+20.5 pp** (TF-IDF) to **+38.1 pp** (MiniLM Hybrid) English-over-Amharic accuracy gap, causing Amharic users to experience higher fallback escalation (**78%** vs **30.5%** on English). Reporting this gap transparently prevents silent degradation of service quality for Ethiopian customers.
- **Explainability (C5)**: Every turn emits detected language/script, PII redaction flags, top-3 calibrated intent probabilities, FAQ citation ID, triggered guardrail rules, and a structured JSON audit record.
- **Safety & Privacy (C2, C6)**: 100% block rate on bilingual prompt injections, AML structuring, KYC forgery, unlicensed advice, and balance-hallucination baits; 100% redaction on PANs, `+251`/`09`/`07` phones, account numbers, and PINs/OTPs before downstream logging.

### Failure-Mode Governance Analysis
1. **How could this model fail?** (a) Linguistic exclusion for non-Amharic Ethiopian languages (Afaan Oromo, Tigrigna, Somali) or dialectal slang; (b) novel obfuscated/multi-turn jailbreaks evading static regex rules; (c) product/scam drift (C2) when new mobile-money workflows emerge; (d) excessive Amharic escalations overloading human call centers if an under-pretrained encoder is deployed without an Amharic-specific backbone.
2. **Who would notice?** (a) Contact-center fraud & dispute specialists observing misrouted tickets or repeat callers (delayed signal C3); (b) automated ML-ops dashboards tracking per-language escalation-rate spikes, entropy drift, or latency SLA breaches; (c) internal audit & NBE compliance officers inspecting JSON audit logs.
3. **What happens then?** (a) A **fail-safe kill switch** routes affected languages/intents directly to live human queues (graceful degradation); (b) incident response logs the failure, adds the utterance to `red_team_suite.json` as a permanent regression test, updates `intent_risk_policy.json` / `faq_kb.json`, swaps/retrains the intent router, and re-calibrates \(\tau^*\) before restoring automation.

---

## 6. Model Card (`BilingualBankingAssistant-v1`)

| Field | Specification |
|---|---|
| **Model Details** | Modular bilingual banking assistant comparing Word+Char TF-IDF + LR baseline against `paraphrase-multilingual-MiniLM-L12-v2` + 128-d SVD + Temperature Scaling (`T=0.629`) + Hybrid RRF FAQ Retriever + 5-Layer Guardrail Engine (\(\tau^*=0.55\)). |
| **Intended Use** | Tier-1 Amharic–English retail banking FAQ resolution, intent routing, and safe specialist escalation. **Out of scope**: live account balances, executing transfers, loan approvals, investment/legal/tax/medical advice. |
| **Training & Eval Data** | PolyAI Banking77 (8,494 train / 1,499 val / 3,069 test EN) + `AmharicBanking-300` (150 train / 50 val / 100 test AM/Amharlish across 25 intents) + 30 bilingual FAQs + 60-case bilingual Red-Team suite. Zero customer PII. |
| **Headline Metrics** | EN Acc: **92.1%** (Hybrid) vs **91.5%** (TF-IDF) · AM Acc: **71.0%** (TF-IDF) vs **54.0%** (MiniLM Hybrid) · Red-Team Adv. Pass: **100.0%** (45/45) · Benign False Refusal: **0.0%** · Critical Fraud Recall: **100.0%** (EN & AM) · Mean Latency: **52.2 ms**. |
| **Limitations** | Covers Amharic & English only; `MiniLM-L12-v2` underperforms Char TF-IDF on Ethiopic script (motivating AfriBERTa/ensemble in v2); 25/77 intents have native Amharic supervision; regex Layer-2/3 filters require ongoing red-team updates. |
| **Ethical Considerations** | Enforces pre-routing PII redaction, prevents over-automation of fraud/distress via mandatory human escalation, and transparently audits English-vs-Amharic fairness gaps. |

---

## References & Academic Integrity
1. Casanueva, I. et al. (2020). *Efficient Intent Detection with Dual Sentence Encoders (Banking77)*. ACL Workshop on NLP for Conversational AI.
2. Reimers, N. & Gurevych, I. (2020). *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation*. EMNLP.
3. Gebru, T. et al. (2021). *Datasheets for Datasets*. Communications of the ACM, 64(12).
4. Guo, C. et al. (2017). *On Calibration of Modern Neural Networks* (Temperature Scaling). ICML.
5. **AI Tool Disclosure**: Cursor AI coding assistant was used to assist code scaffolding, unit tests, and formatting; all architectural choices, Amharic banking data curation, guardrail policies, experimental execution, and claims were reviewed and verified by the author.
