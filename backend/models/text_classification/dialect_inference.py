"""Giao diện inference của bộ phân loại phương ngữ F05 đã hiệu chỉnh."""
from numbers import Integral
from pathlib import Path

import joblib
import numpy as np


class DialectPredictor:
    """Trả xác suất đã hiệu chỉnh trên thang 0–1."""

    def __init__(self, calibrated_model):
        self._model = calibrated_model

    def _predict_batch(self, texts: list[str]):
        if not isinstance(texts, list) or not texts or any(
            not isinstance(text, str) or not text.strip() for text in texts
        ):
            raise ValueError("Nhập chuỗi hoặc danh sách chuỗi không rỗng.")
        return self._model.predict_proba(texts)

    def predict_probabilities(self, text: str) -> list[dict]:
        probabilities = self._predict_batch([text])[0]
        ranked = sorted(
            zip(self._model.classes_, probabilities, strict=True),
            key=lambda item: -item[1],
        )
        return [{"label": str(label), "probability": float(p)} for label, p in ranked]

    def predict_top_k(self, text: str, k: int = 3) -> list[dict]:
        if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= len(self._model.classes_):
            raise ValueError("k phải là số nguyên từ 1 đến 6.")
        return self.predict_probabilities(text)[:k]

    def predict_dialect(self, text: str | list[str]) -> str | list[str]:
        if isinstance(text, str):
            return self.predict_top_k(text, 1)[0]["label"]
        top = np.argmax(self._predict_batch(text), axis=1)
        return self._model.classes_[top].tolist()


def load_predictor(model_path: str | Path | None = None) -> DialectPredictor:
    """Nạp binary joblib tin cậy từ gói đã giải nén."""
    path = Path(model_path) if model_path is not None else Path(__file__).with_name("text_dialect_f05.joblib")
    return DialectPredictor(joblib.load(path)["pipeline"])
