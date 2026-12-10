from .schemas import Translation

MODEL_AVAILABLE = False


def translate(text: str, source_dialect: str, target_dialect: str) -> Translation:
    """Integration point for CP's exported translation model."""
    return Translation(status="model_unavailable")
