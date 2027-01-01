from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

    # Application
    APP_NAME: str
    APP_VERSION: str
    DEBUG: bool
    ENVIRONMENT: str

    # API
    API_PREFIX: str
    HOST: str
    PORT: int

    # LLM Configuration
    LLM_PROVIDER: str
    LLM_MODEL: str
    LLM_BASE_URL: str
    LLM_TEMPERATURE: float
    OPENAI_API_KEY: str

    # EMBEDDING CONFIGURATION
    EMBEDDING_PROVIDER: str
    EMBEDDING_MODEL: str
    EMBEDDING_BASE_URL: str

    # RAG Configuration
    RAG_STRATEGY: str
    RAG_TOP_K: int
    RAG_CHUNK_SIZE: int
    RAG_CHUNK_OVERLAP: int
    RAG_SCORE_THRESHOLD: float

    # VECTOR STORE CONFIGURATION
    VECTOR_STORE_PROVIDER: str
    VECTOR_STORE_PATH: str

    # LLM GENERATION CONFIGURATION
    LLM_MAX_TOKENS: int
    LLM_TIMEOUT: int
    LLM_MAX_RETRIES: int

settings = Settings()