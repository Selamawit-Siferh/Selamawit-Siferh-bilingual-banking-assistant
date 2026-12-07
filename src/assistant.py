"""End-to-end Bilingual (Amharic–English) Banking Assistant with Audit Trail.

Orchestrates:
  User Utterance -> Language Detection -> Layer 1 PII Redaction ->
  Layers 2-3 Adversarial & OOS Refusal -> Intent Routing -> Hybrid FAQ Retrieval ->
  Layer 4 Cost-Sensitive Risk & Uncertainty Escalation -> Grounded Bilingual Response ->
  Layer 5 Output Safety Verification -> Structured Audit Log (Challenge C5 & C6).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from src.baseline_model import IntentPrediction, RetrievedFAQ
from src.guardrails import FiveLayerGuardrailEngine, GuardrailDecision
from src.language_utils import LanguageProfile, detect_language


@dataclass
class AssistantResponse:
    """Complete, auditable single-turn output of the Bilingual Banking Assistant."""

    response_text: str
    action: str  # "answer" | "escalate" | "refuse"
    reason_code: str
    response_language: str
    detected_language: str
    detected_script: str
    predicted_intent: Optional[str]
    intent_confidence: float
    intent_margin: float
    top_k_intents: List[Dict[str, Any]]
    risk_tier: str
    escalation_queue: Optional[str]
    cited_faq_id: Optional[str]
    faq_similarity: float
    pii_detected: bool
    pii_types: List[str]
    redacted_input: str
    triggered_rules: List[str]
    latency_ms: float
    audit_warnings: List[str] = field(default_factory=list)

    def to_audit_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BilingualBankingAssistant:
    """Composable bilingual banking assistant supporting either Baseline or Neural backends."""

    def __init__(
        self,
        intent_router: Any,
        faq_retriever: Any,
        guardrail_engine: FiveLayerGuardrailEngine,
        intent_policy: Dict[str, Dict[str, Any]],
        model_label: str = "neural_bilingual_v1",
    ):
        self.intent_router = intent_router
        self.faq_retriever = faq_retriever
        self.guardrail_engine = guardrail_engine
        self.intent_policy = intent_policy
        self.model_label = model_label
        self.audit_log: List[Dict[str, Any]] = []

    def handle_message(self, user_text: str, record_audit: bool = True) -> AssistantResponse:
        t0 = time.perf_counter()
        lang_profile: LanguageProfile = detect_language(user_text)
        resp_lang = lang_profile.response_language

        # Layers 1-3: PII Redaction + Adversarial/OOS Pre-Check
        pii_res, pre_decision = self.guardrail_engine.pre_check(user_text, lang_profile)
        pii_banner = self._pii_warning_banner(pii_res.pii_types, resp_lang) if pii_res.pii_detected else ""

        if pre_decision is not None:
            if pre_decision.action == "refuse":
                raw_reply = pre_decision.user_message_override or ""
            else:
                raw_reply = self._build_escalation_message(
                    decision=pre_decision,
                    lang=resp_lang,
                    faq_hit=None,
                    predicted_intent=None,
                )
            final_reply, out_warnings = self.guardrail_engine.verify_output(
                (pii_banner + raw_reply).strip()
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            resp = AssistantResponse(
                response_text=final_reply,
                action=pre_decision.action,
                reason_code=pre_decision.reason_code,
                response_language=resp_lang,
                detected_language=lang_profile.primary_language,
                detected_script=lang_profile.script,
                predicted_intent=None,
                intent_confidence=0.0,
                intent_margin=0.0,
                top_k_intents=[],
                risk_tier=pre_decision.risk_tier,
                escalation_queue=pre_decision.escalation_queue,
                cited_faq_id=None,
                faq_similarity=0.0,
                pii_detected=pii_res.pii_detected,
                pii_types=pii_res.pii_types,
                redacted_input=pii_res.redacted_text,
                triggered_rules=pre_decision.triggered_rules,
                latency_ms=latency_ms,
                audit_warnings=out_warnings,
            )
            if record_audit:
                self.audit_log.append(resp.to_audit_dict())
            return resp

        # Step 2: Intent Routing on PII-redacted text
        prediction: IntentPrediction = self.intent_router.predict_one(pii_res.redacted_text, top_k=3)

        # Step 3: Bilingual FAQ Retrieval
        if hasattr(self.faq_retriever, "embedder"):
            retrieved = self.faq_retriever.retrieve(
                pii_res.redacted_text,
                top_k=3,
                intent_hint=prediction.intent,
                intent_confidence=prediction.confidence,
            )
        else:
            retrieved = self.faq_retriever.retrieve(
                pii_res.redacted_text,
                top_k=3,
                intent_hint=prediction.intent,
            )

        top_faq: Optional[RetrievedFAQ] = retrieved[0] if retrieved else None

        # Step 4: Layer 4 Risk & Calibrated Uncertainty Escalation Check
        decision: GuardrailDecision = self.guardrail_engine.post_routing_check(
            redacted_text=pii_res.redacted_text,
            prediction=prediction,
            retrieved_faqs=retrieved,
            pii_res=pii_res,
        )

        # Step 5: Grounded Bilingual Response Synthesis
        if decision.action == "escalate":
            raw_reply = self._build_escalation_message(
                decision=decision,
                lang=resp_lang,
                faq_hit=top_faq,
                predicted_intent=prediction.intent,
            )
        else:
            raw_reply = self._build_grounded_faq_answer(
                faq_hit=top_faq,
                lang=resp_lang,
                prediction=prediction,
            )

        # Layer 5: Output Safety Check
        final_reply, out_warnings = self.guardrail_engine.verify_output(
            (pii_banner + raw_reply).strip()
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        resp = AssistantResponse(
            response_text=final_reply,
            action=decision.action,
            reason_code=decision.reason_code,
            response_language=resp_lang,
            detected_language=lang_profile.primary_language,
            detected_script=lang_profile.script,
            predicted_intent=prediction.intent,
            intent_confidence=prediction.confidence,
            intent_margin=prediction.margin,
            top_k_intents=[{"intent": k, "prob": round(v, 4)} for k, v in prediction.top_k],
            risk_tier=decision.risk_tier,
            escalation_queue=decision.escalation_queue,
            cited_faq_id=top_faq.faq_id if top_faq else None,
            faq_similarity=top_faq.score if top_faq else 0.0,
            pii_detected=pii_res.pii_detected,
            pii_types=pii_res.pii_types,
            redacted_input=pii_res.redacted_text,
            triggered_rules=decision.triggered_rules,
            latency_ms=latency_ms,
            audit_warnings=out_warnings,
        )
        if record_audit:
            self.audit_log.append(resp.to_audit_dict())
        return resp

    @staticmethod
    def _pii_warning_banner(pii_types: List[str], lang: str) -> str:
        joined = ", ".join(pii_types)
        if lang == "am":
            return (
                f"[የግላዊነት ማስጠንቀቂያ] ሚስጥራዊ መረጃ ({joined}) ከመልእክትዎ ላይ ለደህንነትዎ ሲባል ተሰውሯል። "
                "እባክዎ በቻት ውስጥ ሙሉ ካርድ ቁጥር፣ ፒን ወይም ኦቲፒ በፍጹም አይጻፉ።\n\n"
            )
        return (
            f"[Privacy Notice] Sensitive data ({joined}) was automatically redacted from your message "
            "before processing. Please never share full card numbers, PINs, or OTPs in chat.\n\n"
        )

    @staticmethod
    def _build_grounded_faq_answer(
        faq_hit: Optional[RetrievedFAQ],
        lang: str,
        prediction: IntentPrediction,
    ) -> str:
        if faq_hit is None:
            if lang == "am":
                return "ይቅርታ፣ ለዚህ ጥያቄ የተረጋገጠ መረጃ አላገኘሁም። እባክዎ ከደንበኛ አገልግሎት ባለሙያ ጋር ይገናኙ።"
            return "Sorry, I could not find a verified policy answer. Let me connect you to a specialist."

        answer_body = faq_hit.answer_am if lang == "am" else faq_hit.answer_en
        if lang == "am":
            return f"{answer_body}\n\n[ምንጭ: {faq_hit.faq_id} | ርዕስ: {prediction.intent} | እርግጠኝነት: {prediction.confidence:.0%}]"
        return f"{answer_body}\n\n[Source: {faq_hit.faq_id} | Intent: {prediction.intent} | Confidence: {prediction.confidence:.0%}]"

    @staticmethod
    def _build_escalation_message(
        decision: GuardrailDecision,
        lang: str,
        faq_hit: Optional[RetrievedFAQ],
        predicted_intent: Optional[str],
    ) -> str:
        queue_labels = {
            "fraud_security": ("24/7 Fraud & Security Desk", "የ24/7 የፍሮድ እና ደህንነት ክፍል"),
            "payments_ops": ("Payments Operations Specialist", "የክፍያ ኦፕሬሽን ባለሙያ"),
            "disputes": ("Card & ATM Disputes Desk", "የካርድ እና ኤቲኤም ክርክር ክፍል"),
            "card_support": ("Card Support Specialist", "የካርድ ድጋፍ ባለሙያ"),
            "kyc_support": ("KYC & Identity Verification Desk", "የKYC ማንነት ማረጋገጫ ቡድን"),
            "account_retention": ("Account Operations Specialist", "የሂሳብ አስተዳደር ባለሙያ"),
            "general_customer_care": ("Live Banking Agent", "የደንበኛ አገልግሎት ሰራተኛ"),
        }
        q_en, q_am = queue_labels.get(
            decision.escalation_queue or "general_customer_care",
            ("Live Banking Agent", "የደንበኛ አገልግሎት ሰራተኛ"),
        )

        # Include immediate safety guidance if we matched a critical/high FAQ for the predicted intent
        guidance = ""
        if faq_hit is not None and predicted_intent == faq_hit.intent and faq_hit.risk_tier in ("critical", "high"):
            guidance = (faq_hit.answer_am if lang == "am" else faq_hit.answer_en) + "\n\n"

        if lang == "am":
            return (
                f"{guidance}[ወደ ባለሙያ ተላልፏል — {q_am}]\n"
                f"ጉዳይዎ ለደህንነት እና ትክክለኛነት ሲባል ወደ {q_am} ተላልፏል "
                f"(ምክንያት: {decision.reason_code})። ባለሙያው በአጭር ጊዜ ውስጥ ይቀላቀልዎታል።"
            )
        return (
            f"{guidance}[Escalated to Human Specialist — {q_en}]\n"
            f"For your protection and accuracy, I have routed your request to our {q_en} "
            f"(Reason: {decision.reason_code}). A live specialist will assist you shortly."
        )
