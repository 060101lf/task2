from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
from sklearn.preprocessing import LabelEncoder


@dataclass
class EncodedTarget:
    encoder: LabelEncoder
    y: np.ndarray


def fit_label_encoder(values: Iterable[str]) -> LabelEncoder:
    encoder = LabelEncoder()
    encoder.fit(list(values))
    return encoder


def encode_with_label_encoder(values: Iterable[str], encoder: LabelEncoder) -> np.ndarray:
    return encoder.transform(list(values))


def decode_with_label_encoder(values: np.ndarray, encoder: LabelEncoder) -> List[str]:
    return encoder.inverse_transform(values).tolist()
