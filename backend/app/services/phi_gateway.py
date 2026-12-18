from app.core.config import settings
from app.services.deid_service import DeIdentificationService


VALID_EXTERNAL_LLM_MODES = {"disabled", "redacted_text"}


class ExternalLLMBlocked(RuntimeError):
    """Raised before any external request when policy or PHI checks fail."""


_deid = DeIdentificationService()


def external_llm_mode() -> str:
    mode = (settings.EXTERNAL_LLM_MODE or "disabled").strip().lower()
    if mode not in VALID_EXTERNAL_LLM_MODES:
        raise ExternalLLMBlocked("Invalid EXTERNAL_LLM_MODE; external request blocked.")
    return mode


def require_external_text_allowed(text: str) -> str:
    """Fail closed unless mode permits text and no direct identifier is detected.

    The exception contains categories only, never the matching PHI values.
    """
    mode = external_llm_mode()
    if mode == "disabled":
        raise ExternalLLMBlocked("External LLM is disabled by EXTERNAL_LLM_MODE.")
    if not isinstance(text, str):
        raise ExternalLLMBlocked("External LLM accepts text only.")
    categories = _deid.residual_categories(text)
    if categories:
        raise ExternalLLMBlocked(
            "Residual PHI detected; external request blocked: " + ", ".join(categories)
        )
    return text
