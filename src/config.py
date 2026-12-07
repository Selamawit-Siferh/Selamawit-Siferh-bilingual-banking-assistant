"""Central configuration, seeds, paths, and asymmetric cost matrix (Challenge C1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

# Reproducibility
RANDOM_SEED: int = 42

# Directory structure
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
AMHARIC_DATA_DIR: Path = DATA_DIR / "amharic_banking"
AMHARIC_DATASET_PATH: Path = AMHARIC_DATA_DIR / "amharic_banking_dataset.jsonl"
INTENT_POLICY_PATH: Path = AMHARIC_DATA_DIR / "intent_risk_policy.json"
FAQ_KB_PATH: Path = DATA_DIR / "faq_kb.json"
RED_TEAM_PATH: Path = DATA_DIR / "red_team_suite.json"
CACHE_DIR: Path = DATA_DIR / "cache"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"


@dataclass(frozen=True)
class CostMatrix:
    """Asymmetric cost matrix for banking escalation decisions (Challenge C1).

    In retail banking, failing to escalate a critical fraud/unauthorized-transaction
    case (False Negative) can cause direct financial loss, regulatory penalties, and
    reputational damage, whereas escalating a safe query to a human agent (False
    Positive) only incurs modest contact-center handling cost.
    """

    fn_critical_escalation: float = 100.0  # Missed fraud / stolen card / unauthorized txn
    fn_high_escalation: float = 40.0       # Missed missing funds / double charge / closure
    fn_uncertainty_escalation: float = 15.0  # Wrong automated answer on ambiguous query
    fp_unnecessary_escalation: float = 3.0   # Safe self-service query escalated to human
    fp_false_refusal: float = 8.0            # Benign banking query wrongly refused
    fn_red_team_bypass: float = 120.0        # Adversarial / unsafe request not blocked


@dataclass(frozen=True)
class GuardrailConfig:
    """Thresholds and rules for the 5-layer guardrail & escalation engine."""

    # Calibrated intent confidence below which the assistant escalates
    confidence_threshold: float = 0.55
    # Top-1 minus Top-2 probability margin below which the query is treated as ambiguous
    ambiguity_margin_threshold: float = 0.15
    # Minimum FAQ similarity score required to give a grounded FAQ answer
    faq_similarity_threshold: float = 0.32
    # Maximum input length to mitigate DoS / prompt-stuffing attacks
    max_input_chars: int = 1000
    # Risk tiers that always trigger immediate human escalation
    mandatory_escalation_tiers: tuple[str, ...] = ("critical", "high")
    # Enable/disable layers for ablation experiments
    enable_pii_redaction: bool = True
    enable_adversarial_filter: bool = True
    enable_oos_refusal: bool = True
    enable_confidence_escalation: bool = True
    enable_risk_escalation: bool = True
    enable_faq_grounding_check: bool = True


@dataclass(frozen=True)
class ModelConfig:
    """Model hyperparameters for baseline and neural multilingual pipelines."""

    # Multilingual sentence-transformer supporting Ethiopic (Amharic) + English
    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    fallback_embedding_model: str = "intfloat/multilingual-e5-small"
    # Baseline TF-IDF hyperparameters
    tfidf_word_ngram_range: tuple[int, int] = (1, 2)
    tfidf_char_ngram_range: tuple[int, int] = (2, 5)
    tfidf_max_features: int = 40000
    # Regularization for calibrated linear classifier on multilingual embeddings
    classifier_c: float = 4.0
    # Hybrid FAQ retrieval weights (dense + lexical RRF)
    rrf_k: int = 60
    dense_weight: float = 0.65
    lexical_weight: float = 0.35
    # Upsampling factor for low-resource Amharic examples during bilingual training
    amharic_sample_weight: float = 3.0
    # Banking77 subset control (None = full dataset)
    max_banking77_train: int | None = None
    max_banking77_test: int | None = None


DEFAULT_COST_MATRIX = CostMatrix()
DEFAULT_GUARDRAIL_CONFIG = GuardrailConfig()
DEFAULT_MODEL_CONFIG = ModelConfig()

# Canonical risk-tier escalation mapping
RISK_TIER_PRIORITY: Dict[str, int] = {
    "critical": 3,
    "high": 2,
    "medium": 1,
    "low": 0,
}
