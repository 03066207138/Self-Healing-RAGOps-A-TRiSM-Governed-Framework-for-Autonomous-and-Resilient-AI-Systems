from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Central configuration for models, pricing, and self-healing thresholds.
    Balanced for RAG, long PDF survey papers, and thesis demo.
    """

    # API Keys
    OPENAI_API_KEY: str = ""
    GROQ_API_KEY: str = ""

    # Model Settings
    GEN_MODEL: str = "llama-3.1-8b-instant"
    EMB_MODEL: str = "all-MiniLM-L6-v2"

    # Pricing
    PRICE_IN: float = 0.000002
    PRICE_OUT: float = 0.000006

    # Self-Healing Thresholds
    COVERAGE_MIN: float = 0.70
    FAITHFULNESS_MIN: float = 0.78
    HALLUCINATION_MAX: float = 0.20
    SEMANTIC_DRIFT_MAX: float = 0.10

    # Latency / Cost
    LATENCY_SPIKE_PCT: float = 0.25
    LATENCY_WINDOW_MIN: int = 15
    LATENCY_SPIKE_FACTOR: float = 1.50
    COST_MAX: float = 0.03

    # Governance
    GOVERNANCE_MIN: float = 55.0

    # Backward compatibility
    DRIFT_MIN: float = 0.10

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()