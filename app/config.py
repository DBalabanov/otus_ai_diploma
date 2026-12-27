from typing import Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field

Retrieval = Literal["simple", "bm25", "bm25-rewrite", "bm25-guard"]
DEFAULT_RETRIEVAL: Retrieval = "bm25-guard"


class Settings(BaseModel):
    model_config = ConfigDict(
        alias_generator=str.upper,
        validate_default=True,
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )

    llm_base_url: AnyHttpUrl = Field(
        default="http://host.docker.internal:11434/v1", strict=True
    )
    llm_model: str = Field(default="qwen3:8b", min_length=1)
    retrieval: Retrieval = DEFAULT_RETRIEVAL
