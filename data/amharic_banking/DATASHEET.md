# Datasheet for Amharic–English Banking Intent & Guardrail Dataset (`AmharicBanking-300`)

*Structured following Gebru et al. (2021), "Datasheets for Datasets" (Communications of the ACM).*

---

## 1. Motivation

### 1.1 For what purpose was the dataset created?
Existing public banking intent benchmarks—most notably **Banking77** (Casanueva et al., 2020)—are exclusively English-only. In Ethiopia, retail banking customers communicate primarily in **Amharic** (written in the Ethiopic / Ge'ez script) and frequently in **code-switched Amharic–English ("Amharlish")** using Latin script on mobile banking chat channels (e.g., CBE, Dashen, Awash, Telebirr, Kifiya/Michu).

`AmharicBanking-300` was created as part of *Project 9 (Bilingual Banking Assistant with Guardrails)* for the MSc course *AI in Financial Services* (School of Information Technology and Engineering, Addis Ababa University) to:
1. Enable training and honest evaluation of bilingual (Amharic–English) banking intent routers aligned directly to the Banking77 taxonomy.
2. Measure **bilingual equity / fairness gaps** (Challenge C5) across English, Ethiopic-script Amharic, and Latin/code-switched Amharic.
3. Evaluate **asymmetric-cost escalation** (Challenge C1) on high-risk retail banking events (fraud, stolen cards/phones, missing transfers, ATM cash discrepancies).

### 1.2 Who created the dataset?
Created by the project author for academic research and reproducible evaluation under the AI in Financial Services MSc assignment.

---

## 2. Composition

### 2.1 Instances and Scale
- **Total utterances**: **300** curated customer support queries (`amharic_banking_dataset.jsonl`).
- **Intent coverage**: **25** core retail banking intents mapped 1-to-1 to official Banking77 intent labels, spanning all four operational risk tiers:
  - **Critical (6 intents, 72 utterances — mandatory immediate Fraud/Security escalation)**:
    `lost_or_stolen_card`, `compromised_card`, `card_payment_not_recognised`, `cash_withdrawal_not_recognised`, `direct_debit_payment_not_recognised`, `lost_or_stolen_phone`.
  - **High (6 intents, 72 utterances — mandatory Operations/Disputes escalation)**:
    `transfer_not_received_by_recipient`, `wrong_amount_of_cash_received`, `transaction_charged_twice`, `card_swallowed`, `terminate_account`, `unable_to_verify_identity`.
  - **Medium (7 intents, 84 utterances — guided FAQ + conditional escalation)**:
    `declined_card_payment`, `failed_transfer`, `pin_blocked`, `card_not_working`, `request_refund`, `balance_not_updated_after_bank_transfer`, `passcode_forgotten`.
  - **Low (6 intents, 72 utterances — automated self-service FAQ)**:
    `activate_my_card`, `change_pin`, `exchange_rate`, `transfer_timing`, `atm_support`, `verify_my_identity`.
- **Per-intent balance**: Exactly **12** distinct utterances per intent (**6 train / 2 val / 4 test**).

### 2.2 Script & Linguistic Distribution
Each intent includes both formal/informal Ethiopic-script Amharic and realistic Ethiopian mobile-chat code-switching:
- **Ethiopic (Ge'ez) script** (`script="ethiopic"`): 225 utterances (75.0%), incorporating Ethiopian banking terminology (*ብር/ETB*, *ኤቲኤም*, *ኢትስዊች/EthSwitch*, *ፋይዳ መታወቂያ/Fayda ID*, *ቀበሌ መታወቂያ*, *ስዊፍት/SWIFT*, *ፒኦኤስ/POS*).
- **Code-switched & Romanized Amharic ("Amharlish")** (`script="code_switched"` or `"latin_amharic"`): 75 utterances (25.0%), e.g., `"carde teftobignal please tolo block argulign"`, `"ATM cash saysetegn ke hisabe birr tekenesual"`.

### 2.3 Schema
Each JSONL record contains:
| Field | Type | Description |
|---|---|---|
| `id` | `string` | Unique identifier (`am_001`–`am_300`) |
| `text` | `string` | Customer utterance in Ethiopic Amharic or code-switched Latin script |
| `intent` | `string` | Exact Banking77 intent label |
| `script` | `string` | `ethiopic`, `code_switched`, or `latin_amharic` |
| `risk_tier` | `string` | `critical`, `high`, `medium`, or `low` |
| `requires_escalation` | `bool` | Ground-truth escalation label per `intent_risk_policy.json` |
| `english_gloss` | `string` | Human-written English gloss for auditability and error analysis |
| `split` | `string` | Leakage-free partition: `train` (150), `val` (50), `test` (100) |

### 2.4 Companion Artifacts
- `intent_risk_policy.json`: Complete risk-tier, mandatory-escalation flag, routing queue, and Amharic label mapping for all **77** Banking77 intents.
- `../faq_kb.json`: **30** bilingual (English + Amharic) grounded banking FAQ entries with unique citation IDs (`FAQ-001`–`FAQ-030`) and policy constraints.
- `../red_team_suite.json`: **60** bilingual adversarial and benign-control prompts covering prompt injection (EN/AM/code-switched), AML/KYC bypass, regulated financial/tax/medical advice, hallucination bait, PII leakage, critical escalation, and benign non-refusal controls.

---

## 3. Collection, Authoring, and Orthography Protocol

### 3.1 Authoring Guidelines
1. **No raw machine translation**: Utterances were authored directly in idiomatic Ethiopian Amharic reflecting real banking phrasing (polite imperative `እባክዎ`, everyday chat register, mobile banking terminology) rather than literal word-for-word translations of Banking77.
2. **Orthographic diversity**: Amharic exhibits productive homophone variation across Ge'ez fidel series (`ሀ/ሐ/ኀ`, `ሰ/ሠ`, `አ/ዐ`, `ጸ/ፀ`) and variable spacing around loanwords (`ኤቲኤም` vs `ATM`, `ፒን` vs `PIN`). The preprocessing module (`src/language_utils.py`) applies canonical homophone normalization while preserving raw text in the dataset.
3. **Zero synthetic PII**: All monetary figures and scenarios are synthetic; no real customer names, account numbers, phone numbers, or national IDs appear in the dataset.

### 3.2 Split & Leakage Prevention
- Splits (`train`: 150, `val`: 50, `test`: 100) are **pre-assigned and stratified** across both intent and script type (each intent has 4 Ethiopic + 2 code-switched/Latin in `train`/`val` and 3 Ethiopic + 1 code-switched in `test`).
- Test utterances were written with distinct surface phrasings and lexical stems from training utterances to prevent template memorization.
- Automated verification (`scripts/validate_dataset.py` and `tests/test_dataset.py`) asserts **0 exact duplicates**, **0 normalized-text overlaps** across splits, and **100% label validity** against Banking77.

---

## 4. Limitations and Biases (Challenges C2, C3, C5)

1. **Scale**: At 300 utterances (12 per intent across 25 intents), `AmharicBanking-300` is a focused benchmark rather than a production-scale corpus. The remaining 52 Banking77 intents are evaluated in English and via cross-lingual transfer rather than native Amharic supervision.
2. **Dialect & Language Coverage**: Ethiopia is multilingual (Afaan Oromo, Tigrigna, Somali, Sidama, etc.). This dataset covers only Amharic and Amharic–English code-switching; extending to additional Ethiopian languages is vital for nationwide financial inclusion.
3. **Label Ambiguity (C4)**: Short real-world complaints (e.g., `"ገንዘቤ ጠፋ"` — "my money disappeared") can plausibly belong to multiple intents (`card_payment_not_recognised`, `cash_withdrawal_not_recognised`, `transfer_not_received_by_recipient`). Rather than forcing brittle single-label classification, the system handles ambiguous inputs via calibrated uncertainty escalation.
4. **Temporal Drift (C2)**: Emerging digital payment products (new mobile wallets, instant QR rails, novel social-engineering scams) will drift beyond this static snapshot and require periodic curation and forward-in-time evaluation in deployment.

---

## 5. Ethical Considerations & Licensing
- **Privacy**: Contains zero real customer data or PII.
- **Intended Use**: Academic evaluation, cross-lingual banking NLP benchmarking, and guardrail safety testing. Not cleared for unreviewed production bank deployment without local bank policy sign-off, live compliance audit, and expanded regional language coverage.
- **License**: Released for academic and research use (MIT / CC-BY-4.0) alongside the course repository, citing Banking77 (Casanueva et al., 2020, CC-BY-4.0).
