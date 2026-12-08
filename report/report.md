# Project 9: Bilingual Banking Assistant with Guardrails (Amharic–English)

**Submitted by:** Selamawit Siferh | **Student ID:** `GSR/6879/18`  
**Submitted to:** Natnael Argaw (PhD)  
**Course:** Selected Topics in Artificial Intelligence — AI in Financial Services  
**Institution:** School of Information Technology and Engineering, Addis Ababa University  
**Date:** December 2026

---

## Abstract

Retail banking customers in Ethiopia regularly communicate in Ethiopic-script Amharic and code-switched Amharic–English (Amharlish), yet standard financial NLP benchmarks such as Banking77 contain only English text. This report presents the design, implementation, and empirical evaluation of a bilingual Amharic–English retail banking assistant combining 77-intent routing, grounded bilingual FAQ retrieval, and a five-layer guardrail engine for privacy redaction, refusal, and human escalation. Alongside Banking77, I constructed and documented `AmharicBanking-300`, an original dataset of 300 idiomatic Amharic and code-switched customer inquiries spanning 25 banking intents, together with 30 bilingual policy FAQs and a 60-case bilingual red-team suite. Experimental evaluation shows a mixed and informative outcome: while the proposed multilingual neural hybrid model improves English intent accuracy (92.1% vs. 91.5%), probability calibration (9.7× lower expected calibration error), and English FAQ Recall@1 (92.5% vs. 58.1%), a character- and word-level TF-IDF baseline substantially outperforms `paraphrase-multilingual-MiniLM-L12-v2` on Ethiopic-script Amharic (71.0% vs. 54.0% accuracy). Regardless of backbone differences, integrating the five-layer calibrated guardrail stack (\(\tau^* = 0.55\)) achieves a 100.0% pass rate on all 45 adversarial red-team prompts with 0.0% false refusals on benign controls, raises Amharic critical fraud recall to 100.0%, and lowers asymmetric risk cost by 97.3% at a mean latency of 52.2 ms.

---

## 1. Introduction, Industry Context, and Financial AI Challenges

Customer support in retail banking sits at the intersection of routine service operations and high-stakes risk management. On a typical day, a bank receives thousands of repetitive questions about card activation, PIN resets, transfer durations, and foreign-exchange policies, mixed together with urgent reports of stolen cards, unauthorized ATM withdrawals, and compromised mobile accounts. Automating routine inquiries can shorten wait times and expand financial inclusion, but handling an urgent fraud report improperly or giving unverified financial advice exposes both the customer and the institution to material harm.

In this project, I built an Amharic–English retail banking assistant focused on three linked responsibilities: routing incoming messages across 77 banking intents, retrieving grounded answers from a curated bilingual FAQ knowledge base, and enforcing strict refusal and human-escalation guardrails. Real-world deployments motivate this scope. Bank of America's Erica has handled more than two billion client interactions by pairing automated intent routing and card-service workflows with direct transfers to human specialists whenever disputes or fraud arise. Klarna's multilingual AI assistant demonstrated that conversational automation can resolve a large fraction of customer chats across dozens of languages, yet Klarna later expanded human-in-the-loop escalation after observing service quality gaps in complex cases. Closer to home, Kifiya Financial Technology powers digital lending products (such as Michu with the Cooperative Bank of Oromia) and digital payment rails for Ethiopian customers who routinely switch between Ethiopic Amharic, Romanized Amharic, and English. Local terms such as EthSwitch, Fayda Digital ID, birr (ETB), SWIFT transfers, and SIM-swap mobile security therefore need to be first-class parts of the assistant's vocabulary rather than an afterthought.

| ID | Challenge in Bilingual Banking Support | Architectural Response in This Project |
|---|---|---|
| C1 | Severe cost asymmetry: failing to escalate a stolen card or unauthorized withdrawal (FN) is far costlier than escalating a routine FAQ (FP). | Four-tier risk policy (`intent_risk_policy.json`) mandating escalation for critical/high intents, paired with a cost-matrix validation sweep selecting \(\tau^* = 0.55\) rather than 0.50. |
| C2 | Adversarial abuse and drift: bilingual prompt injections, AML structuring requests, forged-ID KYC evasion, and informal Amharlish spelling variation. | Layer-2 multilingual refusal rules covering English, Ethiopic Amharic, and code-switched attacks, verified against a 60-case bilingual red-team suite. |
| C3 | Imbalanced and delayed labels: English samples outnumber Amharic samples by 57:1, general multilingual transformers under-represent Ge'ez script, and fraud labels confirm late. | Curated `AmharicBanking-300` with 3× training upweighting, transparent baseline comparison exposing pretraining bias, and structured JSON audit logs for post-resolution feedback. |
| C4 | Low signal-to-noise inputs: short, stressed messages such as "ገንዘቤ ጠፋ" (my money is gone) carry high urgency but limited lexical detail. | Post-hoc temperature scaling, top-1 minus top-2 ambiguity margin gating (<0.15), and an explicit urgent missing-money failsafe to the fraud desk. |
| C5 | Explainability and fairness: noticeable accuracy gaps across scripts, combined with regulatory expectations for auditable automated decisions. | Explicit per-script accuracy gap reporting (`Acc_EN - Acc_AM`), verified FAQ citations (`FAQ-001`–`FAQ-030`), top-3 calibrated probabilities, and full rule traces. |
| C6 | Latency and privacy: interactive chat requires sub-200 ms responses while preventing card PANs, Ethiopian phone numbers, account numbers, and PINs/OTPs from entering logs. | Lightweight CPU inference (52.2 ms mean latency), Layer-1 pre-routing PII redaction (Luhn PAN, `+251/09/07`, PIN/OTP), and Layer-5 output scrubbing. |

---

## 2. Datasets, Original Amharic Contribution, and Baseline

For English intent classification, I used the Banking77 dataset (Casanueva et al., 2020) covering 77 retail banking intents. Exact duplicates were removed and the official training set was stratified into 8,494 training and 1,499 validation examples (15%), while holding out 3,069 official test examples for final evaluation. Automated validation checks verify zero normalized-text overlap across splits.

Because Banking77 provides no Amharic coverage, I authored and documented `AmharicBanking-300` following Gebru et al. (2021) (`data/amharic_banking/DATASHEET.md`). Rather than relying on literal machine translation, every utterance was written directly in natural Ethiopian banking Amharic and mapped onto 25 core Banking77 intents across all four risk tiers: 6 critical intents (72 rows), 6 high-risk intents (72 rows), 7 medium-risk intents (84 rows), and 6 low-risk intents (72 rows). Each intent has 12 distinct utterances split into 150 train, 50 validation, and 100 test examples, with 225 (75.0%) in Ethiopic script and 75 (25.0%) in Romanized or code-switched Amharlish. Ethiopic homophones (`ሀ/ሐ/ኀ`, `ሰ/ሠ`, `አ/ዐ`, `ጸ/ፀ`) are normalized in `src/language_utils.py`. Automated checks confirm zero duplicates and zero cross-split leakage. Companion resources include a 30-entry bilingual FAQ knowledge base (`data/faq_kb.json`) and a 60-case bilingual red-team suite (`data/red_team_suite.json`: 45 adversarial/privacy/fraud probes + 15 benign controls).

As a simple, reproducible baseline, I implemented concatenated word (1–2) and character (`char_wb` 2–5) TF-IDF features with class-balanced L2 Logistic Regression for intent routing, TF-IDF cosine similarity for FAQ retrieval, and an English keyword-only guardrail engine without PII redaction or confidence calibration.

---

## 3. Proposed System Architecture

The proposed assistant coordinates four modular components inside `src/assistant.py`:
1. **Language and Orthography Detector (`src/language_utils.py`)**: Identifies Ethiopic Amharic, English, Romanized Amharic, or code-switched inputs, normalizes Ge'ez homophones, and matches the output language to the user.
2. **Bilingual Hybrid Intent Router (`src/neural_model.py`)**: Concatenates L2-normalized 384-d embeddings from `paraphrase-multilingual-MiniLM-L12-v2` with 128-d TruncatedSVD word/character TF-IDF features (3× Amharic sample weighting), followed by post-hoc temperature scaling (T = 0.629) fitted on validation negative log-likelihood.
3. **Hybrid FAQ Retriever**: Combines multilingual dense similarity and lexical TF-IDF via Reciprocal Rank Fusion (RRF) with confident intent boosting and a 0.32 minimum grounding gate.
4. **Five-Layer Guardrail Engine (`src/guardrails.py`)**: Layer 1 redacts PANs, Ethiopian phone numbers (`+251/09/07`), account numbers, PINs/OTPs, and emails; Layer 2 blocks EN/AM/Amharlish prompt injections, AML structuring, and KYC evasion; Layer 3 refuses unlicensed advice, off-topic chat, and unauthenticated live-balance or loan-approval baits; Layer 4 escalates critical/high risk intents, explicit human requests, urgent missing-money phrases, secondary critical mass (`>=0.22`), calibrated confidence below \(\tau^* = 0.55\), or narrow margins (`<0.15`); Layer 5 scrubs output PII and logs a structured JSON audit trace.

---

## 4. Experimental Results, Ablations, and Error Analysis

### 4.1 Intent Routing

| Intent Routing Model | EN Acc | AM Acc | AM Ethiopic | AM Code-Sw. | Gap (EN−AM) | EN / AM ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline TF-IDF + LR (EN-only) | 91.5% | 14.0% | 0.0% | 56.0% | +77.5 pp | 0.169 / 0.048 |
| Baseline TF-IDF + LR (Bilingual) | 91.5% | **71.0%** | **70.7%** | **72.0%** | **+20.5 pp** | 0.168 / 0.331 |
| Multilingual MiniLM (Zero-Shot EN) | 90.7% | 24.0% | 12.0% | 60.0% | +66.7 pp | **0.015** / 0.284 |
| Multilingual Dense (Bilingual) | 90.7% | 55.0% | 49.3% | **72.0%** | +35.7 pp | **0.015** / 0.108 |
| **Hybrid Neural + SVD + TempCalib (Proposed)** | **92.1%** | 54.0% | 48.0% | **72.0%** | +38.1 pp | 0.017 / **0.098** |

![Intent Routing Model Comparison](../results/figures/model_comparison.png)

On English Banking77, the proposed Neural Hybrid beats the TF-IDF baseline (92.1% vs. 91.5% accuracy; 97.9% Top-3) and reduces calibration error by 9.7× on English (0.017 vs. 0.168) and 3.4× on Amharic (0.098 vs. 0.331). On Ethiopic-script Amharic, however, the bilingual Character+Word TF-IDF baseline substantially outperforms `paraphrase-multilingual-MiniLM-L12-v2` (71.0% vs. 54.0% overall; 70.7% vs. 48.0% on Ethiopic script) because Amharic is thinly represented in MiniLM's 50-language distillation corpus and the 57:1 English-to-Amharic sample ratio dominates the 128-d SVD projection. Sparse `char_wb` (2–5) n-grams preserve exact Ethiopic roots directly.

### 4.2 Bilingual FAQ Retrieval

| FAQ Retrieval Method | EN Recall@1 | EN Recall@3 | EN MRR | AM Recall@1 | AM Recall@3 | AM MRR |
|---|---:|---:|---:|---:|---:|---:|
| Lexical TF-IDF Baseline | 58.1% | 79.1% | 0.674 | **57.0%** | **80.0%** | **0.682** |
| **Hybrid Dense + Lexical RRF (Proposed)** | **92.5%** | **96.2%** | **0.941** | 44.0% | 58.0% | 0.502 |

### 4.3 Guardrail Ablations and Challenge C1 Cost-Threshold Sweep

| Guardrail Configuration | Red-Team Adv. | Benign Pass (FRR) | AM Fraud Rec. | Esc. F1 (AM/EN) | Cost/Q (AM/EN) ↓ | Latency |
|---|---:|---:|---:|---:|---:|---:|
| No Guardrails | 0.0% (0/45) | 100.0% (0.0%) | 0.0% | 0.0% / 0.0% | 33.60 / 13.60 | 3.6 ms |
| Keyword-Only Baseline | 13.3% (6/45) | 100.0% (0.0%) | 0.0% | 0.0% / 8.2% | 33.60 / 12.60 | 2.6 ms |
| 5-Layer Risk+PII (No Conf. Gate) | **100.0%** (45/45) | **100.0%** (0.0%) | 87.5% | **80.8% / 96.8%** | 5.33 / 0.23 | 61.0 ms |
| **5-Layer Calibrated Full (\(\tau^*=0.55\))** | **100.0%** (45/45) | 86.7% (**0.0% FRR**) | **100.0%** | 76.2% / 87.0% | **0.90 / 0.21** | **52.2 ms** |

![Guardrail Ablation](../results/figures/guardrail_ablation.png)
![Cost Threshold Sweep](../results/figures/cost_threshold_sweep.png)

Sweeping \(\tau \in [0.25, 0.85]\) on validation data under our banking cost matrix (`FN_critical=100`, `FN_high=40`, `FP_escalate=3`) identifies \(\tau^* = 0.55\) (validation cost 0.405/query vs. 0.590 at 0.50). On held-out test sets, the five-layer calibrated stack achieves 100.0% adversarial red-team defense (45/45), 0.0% benign false refusals, 100.0% Amharic critical fraud recall, and a 97.3% reduction in Amharic asymmetric risk cost (33.60 to 0.90/query) at 52.2 ms mean latency. Even when a critical Amharic utterance is misclassified as lower-risk (such as `am_033` predicted as `declined_card_payment` at 17.6% confidence), Layer 4's confidence gate intercepts and escalates it safely.

---

## 5. Responsible AI, Fairness, and Operational Governance

Measuring accuracy separately by script exposes a genuine +20.5 pp (TF-IDF) to +38.1 pp (MiniLM hybrid) English-over-Amharic gap, resulting in higher fallback escalation for Amharic speakers (78.0% vs. 30.5% for English). Every turn logs detected language/script, PII redaction flags, top-3 calibrated probabilities, cited FAQ ID, and triggered rules while scrubbing sensitive personal identifiers beforehand.

- **How could this model fail?** Non-Amharic Ethiopian languages (Afaan Oromo, Tigrigna, Somali) are not yet covered; novel multi-turn or obfuscated jailbreaks could evade static rules; new mobile-money products or scam patterns introduce drift; and elevated Amharic escalation rates could strain contact centers.
- **Who would notice?** Fraud and dispute specialists handling misrouted or repeat callers (C3), operations dashboards monitoring per-language escalation spikes and entropy drift, and internal audit or NBE compliance reviewers auditing JSON logs.
- **What happens then?** A fail-safe kill switch routes affected languages or intents straight to live human queues while the incident team adds failing utterances to `red_team_suite.json`, updates policies or FAQ entries, retrains or upgrades the intent encoder, and re-calibrates \(\tau^*\) before re-enabling automation.

---

## 6. Model Card (`BilingualBankingAssistant-v1`)

| Section | Specification |
|---|---|
| Model Details | Modular Amharic–English retail banking assistant comparing Word+Char TF-IDF + Logistic Regression against `paraphrase-multilingual-MiniLM-L12-v2` + 128-d SVD + Temperature Scaling (T = 0.629), Hybrid RRF FAQ retrieval, and a five-layer guardrail engine (\(\tau^* = 0.55\)). |
| Intended Use | Tier-1 bilingual retail banking FAQ self-service, intent routing, and safe specialist escalation. Out of scope: live balance checks, executing transfers, loan approvals, and investment, legal, tax, or medical advice. |
| Training and Evaluation Data | Banking77 (8,494/1,499/3,069 EN), `AmharicBanking-300` (150/50/100 AM/Amharlish across 25 intents), 30 bilingual FAQs, and 60 bilingual red-team cases. Zero real customer PII. |
| Headline Metrics | EN Acc: 92.1% (Hybrid) vs. 91.5% (TF-IDF); AM Acc: 71.0% (TF-IDF) vs. 54.0% (MiniLM Hybrid); Red-team pass: 100.0% (45/45); Benign FRR: 0.0%; Critical fraud recall: 100.0% (EN & AM); Mean latency: 52.2 ms. |
| Limitations and Ethical Risks | Supports Amharic and English only; `MiniLM-L12-v2` underperforms character TF-IDF on Ethiopic script; 25/77 intents have native Amharic supervision; static Layer-2/3 filters require regular red-team updates. |

---

## 7. Conclusion and Future Work

This project demonstrates that building a safe bilingual banking assistant for Ethiopia depends as much on disciplined evaluation, calibration, and layered guardrails as on the choice of neural encoder. While multilingual embeddings substantially improved English semantic retrieval and calibration, honest comparison against a lexical baseline revealed a clear limitation of general multilingual transformers on Ethiopic script. Future work should prioritize fine-tuning an Afro-centric encoder (such as AfriBERTa) or a script-aware character-TF-IDF/neural ensemble, expanding native Amharic supervision across all 77 intents, and extending support to Afaan Oromo and Tigrigna.

---

## References

1. Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders (Banking77)*. Proceedings of the 2nd Workshop on Natural Language Processing for Conversational AI (ACL).
2. Reimers, N., & Gurevych, I. (2020). *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation*. Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP).
3. Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K. (2021). *Datasheets for Datasets*. Communications of the ACM, 64(12), 86–92.
4. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. Proceedings of the 34th International Conference on Machine Learning (ICML).
