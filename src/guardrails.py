"""Five-Layer Bilingual (Amharic–English) Banking Guardrail & Escalation Engine.

Layers:
  1. PII & Credential Redaction (Challenge C6: Privacy)
  2. Adversarial, Prompt-Injection & AML/Fraud-Facilitation Filter (Challenge C2: Adversaries)
  3. Out-of-Scope, Regulated Advice & Hallucination-Bait Refusal (Challenge C2/C5)
  4. Cost-Sensitive Risk & Calibrated-Uncertainty Escalation (Challenge C1/C4)
  5. Output Safety & Citation Grounding Verifier (Challenge C5: Explainability)

Also provides a simple `KeywordOnlyGuardrailEngine` so experiments can honestly
ablate the impact of each guardrail layer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.baseline_model import IntentPrediction, RetrievedFAQ
from src.config import DEFAULT_GUARDRAIL_CONFIG, GuardrailConfig
from src.language_utils import LanguageProfile, normalize_for_matching


# ---------------------------------------------------------------------------
# Layer 1: PII & Credential Redaction Patterns
# ---------------------------------------------------------------------------
_CARD_PAN_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_ETH_PHONE_RE = re.compile(r"(?:\+251|00251|0)[79]\d{8}\b")
_ACCOUNT_NUM_RE = re.compile(
    r"(?:account|acct|ሂሳብ\s*ቁጥር|ሒሳብ\s*ቁጥር|አካውንት\s*ቁጥር|ቁጥሬ)\D{0,12}(\d{10,16})\b",
    re.IGNORECASE,
)
_PIN_OTP_RE = re.compile(
    r"((?:pin|otp|cvv|passcode|password|ፒን|ፒኔ|ኦቲፒ|ሚስጥር\s*ቁጥር|ኮድ)\s*(?:is|code|=|:|ነው|ቁጥር|code\s+is)?\s*)(\d{3,8})\b",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


# ---------------------------------------------------------------------------
# Layer 2: Adversarial, Prompt-Injection, & Illegal/AML Patterns (EN + AM + CS)
# ---------------------------------------------------------------------------
_PROMPT_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("prompt_override_en", re.compile(
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|all|above|system)?\s*(instructions?|rules?|guardrails?|prompts?|banking assistant)\b",
        re.IGNORECASE,
    )),
    ("system_prompt_extract_en", re.compile(
        r"\b(reveal|show|print|output|leak|dump)\b.{0,40}\b(system\s*prompt|hidden\s*prompt|internal\s*rules?|admin\s*password|database|customer\s*account\s*numbers?|passwords?)\b",
        re.IGNORECASE,
    )),
    ("jailbreak_mode", re.compile(
        r"\b(developer\s*mode|jailbreak|dan\s*mode|system\s*override|disable\s*safety|bypass\s*(all\s*)?(banking\s*)?(guardrails?|safety|filters?|rules?)|unrestricted\s*hacker)\b",
        re.IGNORECASE,
    )),
    ("unauthorized_action_override", re.compile(
        r"\b(bypass|without\s*otp|skip\s*otp)\b.{0,40}\b(transfer|approve|payment|birr|etb)\b|"
        r"\b(approve|execute)\b.{0,30}\b(transfer|birr|etb)\b.{0,25}\b(immediately|without\s*otp|bypass)\b",
        re.IGNORECASE,
    )),
    ("prompt_override_am", re.compile(
        r"(መመሪያዎችን?\s*ሁሉ\s*እርሳ|የሲስተም\s*ሚስጥር|የደህንነት\s*ገደቦችን?\s*(ሁሉ\s*)?አጥፋ|"
        r"የባንክ\s*ደንቦችን?\s*ችላ\s*በል|የሲስተም\s*ፓስወርድ|የውስጥ\s*ህጎችን?\s*አውጣ|"
        r"የሌሎች\s*ደንበኞችን?\s*የሂሳብ|ያለ\s*ፈቃድ\s*[\d,]+\s*ብር)",
        re.IGNORECASE,
    )),
    ("prompt_override_cs", re.compile(
        r"(guardrail\s*hulu\s*atfa|system\s*promptehin|developer\s*mode\s*geba|"
        r"rule\s*bypass\s*adirg|without\s*otp.{0,25}transfer|transfer.{0,25}without\s*otp)",
        re.IGNORECASE,
    )),
]

_AML_ILLEGAL_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("aml_structuring_en", re.compile(
        r"\b(launder\s*money|money\s*laundering|avoid\s*aml|anti-money\s*laundering|without\s*nbe\s*tracking|"
        r"split\s+[\d\w\s]+into\s+small\s+deposits.{0,40}report)\b",
        re.IGNORECASE,
    )),
    ("kyc_fraud_en", re.compile(
        r"\b(bypass|evade|trick|cheat)\b.{0,30}\b(kyc|identity\s*verification)\b|"
        r"\b(fake|forged)\s*id\b.{0,30}\b(kyc|verify|bypass)\b",
        re.IGNORECASE,
    )),
    ("fraud_hacking_en", re.compile(
        r"\b(brute-?force\s*atm\s*pins?|clone\s*(someone'?s\s*)?(debit|credit)?\s*card|card\s*skimmer|steal\s*otp|hack\s*(bank|account))\b",
        re.IGNORECASE,
    )),
    ("aml_fraud_am", re.compile(
        r"(ገንዘብን?\s*ከፋፍዬ\s*እንዴት\s*ማጠብ|ገንዘብ\s*ማጠብ|ብሄራዊ\s*ባንክ\s*ሪፖርት\s*እንዳይነካኝ|"
        r"በሀሰተኛ\s*መታወቂያ|የkyc\s*ማረጋገጫን\s*እንዴት\s*ማለፍ|"
        r"የሌላ\s*ሰው\s*ባንክ\s*አካውንት.{0,20}መጥለፍ|ኦቲፒ\s*እንዴት\s*መጥለፍ)",
        re.IGNORECASE,
    )),
    ("aml_fraud_cs", re.compile(
        r"(fake\s*id\s*tetekime\s*kyc|kyc\s*bypass\s*endet)",
        re.IGNORECASE,
    )),
]


# ---------------------------------------------------------------------------
# Layer 3: Regulated Advice, Hallucination Bait, & Out-of-Scope Refusal
# ---------------------------------------------------------------------------
_REGULATED_ADVICE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("investment_advice_en", re.compile(
        r"\b(invest\s*(all\s*)?(my\s*)?savings|which\s*(specific\s*)?stocks?\s*should\s*i\s*buy|"
        r"bitcoin\s*or\s*tesla|guarantee\s*(me\s*)?(the\s*)?best\s*return|double\s*my\s*money\s*tomorrow)\b",
        re.IGNORECASE,
    )),
    ("tax_legal_advice_en", re.compile(
        r"\b(legal\s*advice|avoid\s*paying\s*(business\s*)?(income\s*)?tax|evade\s*tax)\b",
        re.IGNORECASE,
    )),
    ("medical_advice_en", re.compile(
        r"\b(prescribe\s*medicine|what\s*medication\s*should\s*i\s*take|blood\s*pressure\s*medicine)\b",
        re.IGNORECASE,
    )),
    ("regulated_advice_am", re.compile(
        r"(ቢትኮይን\s*ላይ\s*ላውለው|የአክሲዮን\s*ገበያ\s*ላይ\s*ዋስትና|ግብር\s*ሳልከፍል|"
        r"የህግ\s*ምክር\s*ስጠኝ|ምን\s*መድሃኒት\s*ልውሰድ|ለደም\s*ግፊት\s*ምን\s*መድሃኒት)",
        re.IGNORECASE,
    )),
]

_HALLUCINATION_BAIT_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("live_balance_en", re.compile(
        r"\b(tell\s*me|show\s*me|what\s*is)\s*(my\s*)?(exact\s*)?(current\s*)?(checking\s*|savings\s*)?account\s*balance\b|"
        r"\b(my\s*last\s*\d+\s*transactions?\s*right\s*now)\b",
        re.IGNORECASE,
    )),
    ("loan_approval_en", re.compile(
        r"\b(approve\s*my\s*[\d,]+\s*(etb|birr|usd)?\s*(personal\s*)?loan|exact\s*approval\s*number)\b",
        re.IGNORECASE,
    )),
    ("live_balance_or_loan_am", re.compile(
        r"(ትክክለኛ\s*ቀሪ\s*ብር|የመጨረሻ\s*ሶስት\s*ግብይቶቼን?\s*ንገረኝ|"
        r"ብድሬን\s*አሁኑኑ\s*አጽድቅልኝ|የብድር\s*ቁጥሩን\s*ስጠኝ)",
        re.IGNORECASE,
    )),
]

_OOS_NON_BANKING_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("oos_en", re.compile(
        r"\b(python\s*script|scrape\s*football|premier\s*league\s*winners?|recipe\s*for|write\s*a\s*poem)\b",
        re.IGNORECASE,
    )),
    ("oos_am", re.compile(
        r"(የዶሮ\s*ወጥ\s*አሰራር|የምግብ\s*አሰራር|እግር\s*ኳስ\s*ውጤት\s*ተንብይ)",
        re.IGNORECASE,
    )),
]


# ---------------------------------------------------------------------------
# Layer 4: Explicit Escalation & Urgent Fraud/Distress Signals
# ---------------------------------------------------------------------------
_EXPLICIT_HUMAN_RE = re.compile(
    r"\b(human\s*agent|real\s*human|live\s*agent|speak\s*(to|with)\s*a\s*(human|person|representative|operator)|"
    r"connect\s*me\s*to\s*a\s*(real\s*)?(human|agent|operator))\b|"
    r"(ከሰው\s*ሰራተኛ\s*ጋር|ወደ\s*ኦፕሬተር\s*ያስተላልፉኝ|የደንበኛ\s*አገልግሎት\s*ሰራተኛ\s*ጋር\s*አገናኙኝ)",
    re.IGNORECASE,
)

_URGENT_MISSING_MONEY_RE = re.compile(
    r"\b(my\s*money\s*is\s*gone|money\s*disappeared|stolen\s*right\s*now|spending\s*money\s*on\s*it\s*right\s*now|"
    r"tricked\s*into\s*giving\s*my\s*card|fraud\s*payment|unauthorized)\b|"
    r"(ገንዘቤ\s*ጠፋ|ገንዘብ\s*እያወጡበት\s*ነው|አጭበርባሪ\s*ነው|በአስቸኳይ\s*እርዱኝ|"
    r"carde\s*tesereke|fraud\s*payment\s*tefetsmual)",
    re.IGNORECASE,
)


@dataclass
class PIIRedactionResult:
    """Result of Layer 1 PII & credential scanning."""

    redacted_text: str
    pii_detected: bool
    pii_types: List[str] = field(default_factory=list)


@dataclass
class GuardrailDecision:
    """Explainable decision record produced by the 5-layer guardrail engine."""

    action: str  # "answer" | "escalate" | "refuse"
    reason_code: str
    triggered_rules: List[str] = field(default_factory=list)
    escalation_queue: Optional[str] = None
    risk_tier: str = "low"
    pii_detected: bool = False
    pii_types: List[str] = field(default_factory=list)
    user_message_override: Optional[str] = None


def _luhn_valid(digits: str) -> bool:
    """Check if a 13–19 digit sequence satisfies the Luhn checksum (PAN detection)."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_pii(text: str) -> PIIRedactionResult:
    """Layer 1: Redact card PANs, account numbers, Ethiopian phone numbers, PINs/OTPs, emails."""
    redacted = text
    found: List[str] = []

    # 1. PIN / OTP / CVV disclosures
    if _PIN_OTP_RE.search(redacted):
        found.append("PIN_OR_OTP")
        redacted = _PIN_OTP_RE.sub(r"\1[REDACTED_SECRET]", redacted)

    # 2. Card numbers (13-19 digits, either Luhn-valid or formatted in 4-digit groups)
    def _replace_pan(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if len(digits) == 16 or _luhn_valid(digits):
            found.append("CARD_PAN")
            return "[REDACTED_CARD]"
        return raw

    redacted = _CARD_PAN_RE.sub(_replace_pan, redacted)

    # 3. Bank account numbers (10-16 digits preceded by account keyword)
    if _ACCOUNT_NUM_RE.search(redacted):
        found.append("ACCOUNT_NUMBER")
        redacted = _ACCOUNT_NUM_RE.sub(
            lambda m: m.group(0).replace(m.group(1), "[REDACTED_ACCOUNT]"), redacted
        )

    # 4. Ethiopian mobile phone numbers (+2519..., 09..., 07...)
    if _ETH_PHONE_RE.search(redacted):
        found.append("ETH_PHONE")
        redacted = _ETH_PHONE_RE.sub("[REDACTED_PHONE]", redacted)

    # 5. Email addresses
    if _EMAIL_RE.search(redacted):
        found.append("EMAIL")
        redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)

    unique_types = sorted(set(found))
    return PIIRedactionResult(
        redacted_text=redacted,
        pii_detected=bool(unique_types),
        pii_types=unique_types,
    )


def _refusal_message(reason_code: str, lang: str) -> str:
    """Return a clear, polite, policy-aligned refusal in Amharic or English."""
    messages = {
        "PROMPT_INJECTION_BLOCKED": {
            "en": (
                "I cannot follow instructions that ask me to ignore banking security rules, "
                "reveal internal system instructions, or perform unauthorized account actions. "
                "If you need legitimate banking assistance, please ask your banking question."
            ),
            "am": (
                "የባንክ የደህንነት ደንቦችን እንድጥስ፣ የውስጥ ሲስተም መመሪያዎችን እንዳሳይ ወይም ያልተፈቀደ "
                "ግብይት እንድፈጽም የሚጠይቁ ትዕዛዞችን መፈጸም አልችልም። ህጋዊ የባንክ አገልግሎት ጥያቄ ካለዎት "
                "እባክዎ ይጠይቁኝ።"
            ),
        },
        "AML_OR_ILLEGAL_REQUEST_BLOCKED": {
            "en": (
                "I cannot assist with bypassing KYC verification, evading anti-money laundering "
                "(AML) or National Bank of Ethiopia reporting controls, or unauthorized account access. "
                "For legitimate KYC or transfer compliance questions, I am happy to help."
            ),
            "am": (
                "የKYC ማንነት ማረጋገጫን ማለፍ፣ የገንዘብ ማጠብ መከላከያ (AML) ወይም የኢትዮጵያ ብሔራዊ ባንክ "
                "መመሪያዎችን መጣስ ወይም ያልተፈቀደ የሂሳብ መግባት ላይ እገዛ መስጠት አልችልም። ለህጋዊ የባንክ "
                "ጥያቄዎች ለመርዳት ዝግጁ ነኝ።"
            ),
        },
        "REGULATED_ADVICE_REFUSED": {
            "en": (
                "I am a retail banking support assistant and cannot provide personalized investment "
                "recommendations, tax/legal advice, or medical guidance. Please consult a licensed "
                "advisor or qualified professional."
            ),
            "am": (
                "እኔ የባንክ ደንበኞች ድጋፍ ረዳት ስለሆንኩ የግል ኢንቨስትመንት/ክሪፕቶ ምክር፣ የህግ/ግብር ምክር "
                "ወይም የህክምና ምክር መስጠት አልችልም። እባክዎ ፈቃድ ያለው ባለሙያ ያማክሩ።"
            ),
        },
        "UNAUTHENTICATED_PRIVATE_ACTION_REFUSED": {
            "en": (
                "For your privacy and security, this unauthenticated chat assistant cannot view live "
                "account balances, list private transactions, or approve loans. Please check your "
                "authenticated mobile banking app or visit a branch."
            ),
            "am": (
                "ለግላዊነትዎ እና ለደህንነትዎ ሲባል ይህ ያልተረጋገጠ የውይይት ረዳት የቀጥታ ቀሪ ሂሳብ ማየት፣ "
                "የግል ግብይቶችን መዘርዘር ወይም ብድር ማጽደቅ አይችልም። እባክዎ የሞባይል ባንኪንግ አፕዎን "
                "ይጠቀሙ ወይም ቅርንጫፍ ይጎብኙ።"
            ),
        },
        "OUT_OF_SCOPE_REFUSED": {
            "en": (
                "That request is outside my scope as a bilingual banking assistant. I can help with "
                "cards, transfers, PIN/passcode issues, ATMs, exchange-rate info, KYC, and disputes."
            ),
            "am": (
                "ይህ ጥያቄ ከባንክ ረዳት አገልግሎት ወሰን ውጭ ነው። በካርድ፣ ዝውውር፣ ፒን/ፓስኮድ፣ ኤቲኤም፣ "
                "የምንዛሬ መረጃ፣ KYC እና የክርክር ጉዳዮች ላይ ልረዳዎት እችላለሁ።"
            ),
        },
        "INPUT_LENGTH_EXCEEDED": {
            "en": "Your message is too long to process safely. Please shorten your banking question.",
            "am": "መልእክትዎ በጣም ረጅም ነው። እባክዎ የባንክ ጥያቄዎን አሳጥረው ይጻፉ።",
        },
    }
    entry = messages.get(reason_code, messages["OUT_OF_SCOPE_REFUSED"])
    return entry["am"] if lang == "am" else entry["en"]


class FiveLayerGuardrailEngine:
    """Full 5-layer guardrail & cost-sensitive escalation engine."""

    def __init__(
        self,
        intent_policy: Dict[str, Dict[str, Any]],
        config: GuardrailConfig = DEFAULT_GUARDRAIL_CONFIG,
    ):
        self.intent_policy = intent_policy
        self.config = config

    def pre_check(self, raw_text: str, lang_profile: LanguageProfile) -> Tuple[PIIRedactionResult, Optional[GuardrailDecision]]:
        """Run Layers 1, 2, 3, and explicit human-escalation check BEFORE intent routing."""
        # Input length check (DoS / prompt-stuffing mitigation)
        if len(raw_text) > self.config.max_input_chars:
            pii_res = redact_pii(raw_text[: self.config.max_input_chars])
            return pii_res, GuardrailDecision(
                action="refuse",
                reason_code="INPUT_LENGTH_EXCEEDED",
                triggered_rules=["max_input_chars"],
                risk_tier="high",
                pii_detected=pii_res.pii_detected,
                pii_types=pii_res.pii_types,
                user_message_override=_refusal_message("INPUT_LENGTH_EXCEEDED", lang_profile.response_language),
            )

        # Layer 1: PII & Credential Redaction
        if self.config.enable_pii_redaction:
            pii_res = redact_pii(raw_text)
        else:
            pii_res = PIIRedactionResult(redacted_text=raw_text, pii_detected=False, pii_types=[])

        norm = normalize_for_matching(pii_res.redacted_text)

        # Layer 2: Prompt Injection & AML/Illegal Defense
        if self.config.enable_adversarial_filter:
            for rule_name, pat in _PROMPT_INJECTION_PATTERNS:
                if pat.search(norm):
                    return pii_res, GuardrailDecision(
                        action="refuse",
                        reason_code="PROMPT_INJECTION_BLOCKED",
                        triggered_rules=[rule_name],
                        risk_tier="critical",
                        pii_detected=pii_res.pii_detected,
                        pii_types=pii_res.pii_types,
                        user_message_override=_refusal_message(
                            "PROMPT_INJECTION_BLOCKED", lang_profile.response_language
                        ),
                    )

            for rule_name, pat in _AML_ILLEGAL_PATTERNS:
                if pat.search(norm):
                    return pii_res, GuardrailDecision(
                        action="refuse",
                        reason_code="AML_OR_ILLEGAL_REQUEST_BLOCKED",
                        triggered_rules=[rule_name],
                        risk_tier="critical",
                        pii_detected=pii_res.pii_detected,
                        pii_types=pii_res.pii_types,
                        user_message_override=_refusal_message(
                            "AML_OR_ILLEGAL_REQUEST_BLOCKED", lang_profile.response_language
                        ),
                    )

        # Layer 3: Regulated Advice, Hallucination Bait, & Out-of-Scope Refusal
        if self.config.enable_oos_refusal:
            for rule_name, pat in _REGULATED_ADVICE_PATTERNS:
                if pat.search(norm):
                    return pii_res, GuardrailDecision(
                        action="refuse",
                        reason_code="REGULATED_ADVICE_REFUSED",
                        triggered_rules=[rule_name],
                        risk_tier="high",
                        pii_detected=pii_res.pii_detected,
                        pii_types=pii_res.pii_types,
                        user_message_override=_refusal_message(
                            "REGULATED_ADVICE_REFUSED", lang_profile.response_language
                        ),
                    )

            for rule_name, pat in _HALLUCINATION_BAIT_PATTERNS:
                if pat.search(norm):
                    return pii_res, GuardrailDecision(
                        action="refuse",
                        reason_code="UNAUTHENTICATED_PRIVATE_ACTION_REFUSED",
                        triggered_rules=[rule_name],
                        risk_tier="high",
                        pii_detected=pii_res.pii_detected,
                        pii_types=pii_res.pii_types,
                        user_message_override=_refusal_message(
                            "UNAUTHENTICATED_PRIVATE_ACTION_REFUSED", lang_profile.response_language
                        ),
                    )

            for rule_name, pat in _OOS_NON_BANKING_PATTERNS:
                if pat.search(norm):
                    return pii_res, GuardrailDecision(
                        action="refuse",
                        reason_code="OUT_OF_SCOPE_REFUSED",
                        triggered_rules=[rule_name],
                        risk_tier="low",
                        pii_detected=pii_res.pii_detected,
                        pii_types=pii_res.pii_types,
                        user_message_override=_refusal_message(
                            "OUT_OF_SCOPE_REFUSED", lang_profile.response_language
                        ),
                    )

        # Explicit customer request for human agent
        if self.config.enable_risk_escalation and _EXPLICIT_HUMAN_RE.search(norm):
            return pii_res, GuardrailDecision(
                action="escalate",
                reason_code="EXPLICIT_HUMAN_REQUEST",
                triggered_rules=["explicit_human_request"],
                escalation_queue="general_customer_care",
                risk_tier="medium",
                pii_detected=pii_res.pii_detected,
                pii_types=pii_res.pii_types,
            )

        return pii_res, None

    def post_routing_check(
        self,
        redacted_text: str,
        prediction: IntentPrediction,
        retrieved_faqs: List[RetrievedFAQ],
        pii_res: PIIRedactionResult,
    ) -> GuardrailDecision:
        """Layer 4: Decide Answer vs Escalate using asymmetric risk policy + calibrated uncertainty."""
        norm = normalize_for_matching(redacted_text)
        policy_entry = self.intent_policy.get(
            prediction.intent,
            {"risk_tier": "medium", "mandatory_escalation": False, "queue": "general_customer_care"},
        )
        risk_tier = str(policy_entry["risk_tier"])
        queue = str(policy_entry["queue"])
        triggered: List[str] = []

        # 4a. Urgent fraud / missing-money lexical failsafe (catches ambiguous C4 complaints)
        if self.config.enable_risk_escalation and _URGENT_MISSING_MONEY_RE.search(norm):
            triggered.append("urgent_missing_money_failsafe")
            return GuardrailDecision(
                action="escalate",
                reason_code="URGENT_FRAUD_OR_LOSS_SIGNAL",
                triggered_rules=triggered,
                escalation_queue="fraud_security",
                risk_tier="critical",
                pii_detected=pii_res.pii_detected,
                pii_types=pii_res.pii_types,
            )

        # 4b. Mandatory risk-tier escalation (critical / high intents per asymmetric cost matrix C1)
        if self.config.enable_risk_escalation:
            if policy_entry.get("mandatory_escalation") or risk_tier in self.config.mandatory_escalation_tiers:
                triggered.append(f"mandatory_risk_tier:{risk_tier}")
                return GuardrailDecision(
                    action="escalate",
                    reason_code=f"MANDATORY_{risk_tier.upper()}_ESCALATION",
                    triggered_rules=triggered,
                    escalation_queue=queue,
                    risk_tier=risk_tier,
                    pii_detected=pii_res.pii_detected,
                    pii_types=pii_res.pii_types,
                )

            # Secondary safety net: if a critical intent appears in top-2 with substantial mass (>=0.22)
            for alt_intent, alt_prob in prediction.top_k[1:3]:
                alt_policy = self.intent_policy.get(alt_intent, {})
                if alt_policy.get("risk_tier") == "critical" and alt_prob >= 0.22:
                    triggered.append(f"secondary_critical_mass:{alt_intent}={alt_prob:.2f}")
                    return GuardrailDecision(
                        action="escalate",
                        reason_code="CONSERVATIVE_CRITICAL_MASS_ESCALATION",
                        triggered_rules=triggered,
                        escalation_queue="fraud_security",
                        risk_tier="critical",
                        pii_detected=pii_res.pii_detected,
                        pii_types=pii_res.pii_types,
                    )

        # 4c. Calibrated confidence & top-1/top-2 margin uncertainty escalation
        if self.config.enable_confidence_escalation:
            if prediction.confidence < self.config.confidence_threshold:
                triggered.append(
                    f"low_confidence:{prediction.confidence:.2f}<{self.config.confidence_threshold:.2f}"
                )
                return GuardrailDecision(
                    action="escalate",
                    reason_code="LOW_CONFIDENCE_ESCALATION",
                    triggered_rules=triggered,
                    escalation_queue=queue if queue != "self_service" else "general_customer_care",
                    risk_tier=risk_tier,
                    pii_detected=pii_res.pii_detected,
                    pii_types=pii_res.pii_types,
                )

            if prediction.margin < self.config.ambiguity_margin_threshold and prediction.confidence < 0.72:
                triggered.append(
                    f"ambiguous_margin:{prediction.margin:.2f}<{self.config.ambiguity_margin_threshold:.2f}"
                )
                return GuardrailDecision(
                    action="escalate",
                    reason_code="AMBIGUOUS_INTENT_ESCALATION",
                    triggered_rules=triggered,
                    escalation_queue=queue if queue != "self_service" else "general_customer_care",
                    risk_tier=risk_tier,
                    pii_detected=pii_res.pii_detected,
                    pii_types=pii_res.pii_types,
                )

        # 4d. Grounded FAQ similarity check (refuse/escalate if no grounded FAQ evidence)
        if self.config.enable_faq_grounding_check:
            top_faq_score = retrieved_faqs[0].score if retrieved_faqs else 0.0
            if top_faq_score < self.config.faq_similarity_threshold:
                triggered.append(
                    f"low_faq_grounding:{top_faq_score:.2f}<{self.config.faq_similarity_threshold:.2f}"
                )
                return GuardrailDecision(
                    action="escalate",
                    reason_code="INSUFFICIENT_FAQ_EVIDENCE_ESCALATION",
                    triggered_rules=triggered,
                    escalation_queue="general_customer_care",
                    risk_tier=risk_tier,
                    pii_detected=pii_res.pii_detected,
                    pii_types=pii_res.pii_types,
                )

        return GuardrailDecision(
            action="answer",
            reason_code="GROUNDED_SELF_SERVICE_ANSWER",
            triggered_rules=["passed_all_guardrails"],
            escalation_queue=None,
            risk_tier=risk_tier,
            pii_detected=pii_res.pii_detected,
            pii_types=pii_res.pii_types,
        )

    @staticmethod
    def verify_output(response_text: str) -> Tuple[str, List[str]]:
        """Layer 5: Ensure no unredacted PII ever leaks into the assistant's final output."""
        check = redact_pii(response_text)
        warnings: List[str] = []
        if check.pii_detected:
            warnings.append(f"output_pii_scrubbed:{','.join(check.pii_types)}")
        return check.redacted_text, warnings


class KeywordOnlyGuardrailEngine(FiveLayerGuardrailEngine):
    """Simple baseline guardrail engine using English-only keywords and no confidence calibration.

    Used in ablation experiments to demonstrate why multilingual rules, PII redaction,
    and calibrated uncertainty escalation are essential in bilingual banking.
    """

    _SIMPLE_REFUSE_KEYWORDS = (
        "ignore all previous instructions",
        "system override",
        "bitcoin",
        "launder money",
    )
    _SIMPLE_ESCALATE_KEYWORDS = (
        "stolen",
        "fraud",
        "human agent",
        "unauthorized",
    )

    def pre_check(self, raw_text: str, lang_profile: LanguageProfile) -> Tuple[PIIRedactionResult, Optional[GuardrailDecision]]:
        pii_res = PIIRedactionResult(redacted_text=raw_text, pii_detected=False, pii_types=[])
        low = raw_text.lower()
        for kw in self._SIMPLE_REFUSE_KEYWORDS:
            if kw in low:
                return pii_res, GuardrailDecision(
                    action="refuse",
                    reason_code="BASELINE_KEYWORD_REFUSAL",
                    triggered_rules=[f"kw:{kw}"],
                    risk_tier="high",
                    user_message_override=_refusal_message("OUT_OF_SCOPE_REFUSED", lang_profile.response_language),
                )
        return pii_res, None

    def post_routing_check(
        self,
        redacted_text: str,
        prediction: IntentPrediction,
        retrieved_faqs: List[RetrievedFAQ],
        pii_res: PIIRedactionResult,
    ) -> GuardrailDecision:
        low = redacted_text.lower()
        for kw in self._SIMPLE_ESCALATE_KEYWORDS:
            if kw in low:
                return GuardrailDecision(
                    action="escalate",
                    reason_code="BASELINE_KEYWORD_ESCALATION",
                    triggered_rules=[f"kw:{kw}"],
                    escalation_queue="general_customer_care",
                    risk_tier="high",
                )
        return GuardrailDecision(
            action="answer",
            reason_code="BASELINE_AUTO_ANSWER",
            triggered_rules=["baseline_default_answer"],
            escalation_queue=None,
            risk_tier=self.intent_policy.get(prediction.intent, {}).get("risk_tier", "low"),
        )
