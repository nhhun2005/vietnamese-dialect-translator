"""Đặc trưng từ điển F05; dùng chung khi train và khi nạp model."""
import re
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import normalize

class DialectFeatures(BaseEstimator, TransformerMixin):
    """Tạo sáu điểm từ điển theo thứ tự nhãn, rồi chuẩn hóa L2."""
    def __init__(self, dialect_dict, labels):
        self.dialect_dict = dialect_dict
        self.labels = labels

    def fit(self, X, y=None):
        # Biên Unicode tránh khớp cụm từ ở giữa một từ khác.
        self.patterns_ = [[(re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)"), float(weight))
                           for term, weight in self.dialect_dict[label].items()]
                          for label in self.labels]
        return self

    def raw_scores(self, X):
        # Mỗi lượt xuất hiện đóng góp trọng số; không học từ nhãn hay test.
        lowered = [text.lower() for text in X]
        return np.asarray([[sum(len(rx.findall(text)) * w for rx, w in patterns)
                            for patterns in self.patterns_] for text in lowered], dtype=np.float32)

    def transform(self, X):
        # Chuẩn hóa mỗi câu, chuyển sang ma trận thưa để ghép TF-IDF.
        return csr_matrix(normalize(self.raw_scores(X), norm="l2", copy=False))
