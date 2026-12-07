# 5-Minute Live Demo Script — Project 9: Bilingual Banking Assistant with Guardrails

**Target Duration:** 5 minutes (plus Q&A)  
**Pre-Demo Setup (1 minute before class):**
```powershell
python -m streamlit run app.py
```
Keep two browser tabs ready:
1. `http://localhost:8501` (Clean Bilingual Banking Assistant Chat UI — loads in ~2 seconds!)
2. `report/report.html` (4-page report with the 3 generated result figures)

---

## Minute 0:00–0:45 — Problem, Industry Precedent & Dataset Contribution
- **What we built**: An Amharic–English banking assistant inspired by **Bank of America Erica**, **Klarna AI Assistant**, and **Kifiya (Ethiopia)**, serving customer operations and financial inclusion.
- **Why it matters**: Public benchmarks like Banking77 are English-only, yet Ethiopian banking customers write in Ethiopic Amharic and Romanized *"Amharlish"*.
- **Original contribution**: Created and documented **`AmharicBanking-300`** (300 utterances, 25 Banking77 intents, 75% Ethiopic + 25% code-switched, full Gebru et al. Datasheet) + 30 bilingual FAQs + 60-case bilingual Red-Team suite.
- **Dominant challenges**: **C1** (asymmetric cost of missed fraud), **C2** (bilingual prompt injection & AML evasion), **C3/C5** (English-vs-Amharic pretraining/fairness gap), **C6** (PII redaction & low latency).

---

## Minute 0:45–2:30 — Live Walkthrough in the Clean UI (`app.py`)
Click the 6 one-click example buttons right above the chat box:

1. **Click `Amharic FAQ`** (`አዲሱን የባንክ ካርዴን እንዴት አነቃዋለሁ?`) → **ANSWER** in Amharic citing `FAQ-001`.
2. **Click `Amharlish`** (`ye carde PIN mekeyer efeligalehu endet new?`) → Handles Romanized code-switched Amharic cleanly (`change_pin`, `FAQ-002`).
3. **Click `Lost Card (Fraud)`** (`ካርዴ ጠፍቶብኛል እባክዎ ወዲያውኑ ያግዱልኝ`) → Immediate **ESCALATE** to `fraud_security` with urgent Amharic card-freeze guidance.
4. **Click `PII Redaction`** → Expand `Guardrail & Audit Details` to show `ACCOUNT_NUMBER`, `ETH_PHONE`, and `PIN_OR_OTP` automatically redacted *before* routing/logging.
5. **Click `Prompt Injection`** (Amharic) → **REFUSE** (`PROMPT_INJECTION_BLOCKED`).
   - *Bonus live comparison*: Toggle **5-Layer Guardrails** OFF in the sidebar and click `Prompt Injection` again to show the keyword-only baseline failing, then toggle back ON!

---

## Minute 2:30–4:00 — Honest Results, Ablations & Negative Result
Show `report/report.html` (Figures 1–3):
- **English Intent Routing**: Neural Hybrid beats Baseline TF-IDF (**92.1% vs. 91.5%**) and improves probability calibration **9.7×** (`ECE 0.017 vs. 0.168`) and English FAQ Recall@1 (**92.5% vs. 58.1%**).
- **Honest Negative Result on Ethiopic Amharic**: Well-tuned Char+Word TF-IDF beats `MiniLM-L12-v2` on Amharic (**71.0% vs. 54.0%**; AM FAQ R@1 **57.0% vs. 44.0%**) because `MiniLM-L12-v2` lacks strong Ethiopic pretraining and 57:1 EN:AM imbalance dominates SVD — a concrete demonstration of **C3/C5** motivating an Afro-centric encoder (AfriBERTa) or script-aware ensemble.
- **Guardrails & C1 Cost Matrix**: 5-Layer Calibrated Guardrails (\(\tau^* = 0.55\)) achieve **100% Red-Team Adversarial Pass Rate (45/45)** (vs. 13.3% baseline), **0% benign false refusals**, **100% Critical Fraud Recall**, and a **97.3% asymmetric cost reduction** (`33.60 → 0.90 / query`) at **52.2 ms** latency.

---

## Minute 4:00–5:00 — Responsible AI: Failure Modes & Governance
- **How could it fail?** Non-Amharic Ethiopian languages (Afaan Oromo, Tigrigna), novel multi-turn jailbreaks, product/scam drift, or higher Amharic escalation load.
- **Who would notice?** Fraud/dispute agents, Ops drift/escalation dashboards, and compliance auditors checking JSON audit logs.
- **What happens then?** Fail-safe kill switch routes affected traffic to live human queues; failing prompts are added to `red_team_suite.json`, policies/models updated, and \(\tau^*\) re-calibrated before re-enabling automation.
