from typing import Literal, get_args

from pydantic import BaseModel, Field

Dialect = Literal["Ha Noi", "Thanh Hoa", "Nghe An", "Hue", "Da Nang", "Dong Nam Bo"]
DIALECT_NAMES = dict(
    zip(
        get_args(Dialect),
        (
            "Hà Nội",
            "Thanh Hóa",
            "Nghệ An",
            "Huế",
            "Đà Nẵng",
            "Đông Nam Bộ",
        ),
        strict=True,
    )
)


class Prediction(BaseModel):
    label: Dialect
    probability: float = Field(ge=0, le=1)


class Translation(BaseModel):
    status: Literal["available", "model_unavailable"]
    text: str | None = None


class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    source_dialect: Dialect
    target_dialect: Dialect


class AnalysisResult(BaseModel):
    detected_dialect: Dialect
    target_dialect: Dialect
    transcript: str
    audio_predictions: list[Prediction]
    text_predictions: list[Prediction]
    translation: Translation
