from typing import List
import numpy as np


def add_vectors(vec1: List[float], vec2: List[float]) -> List[float]:
    if len(vec1) != len(vec2):
        raise ValueError("vectors must be equal lenght")

    new_vector = []
    for i in range(len(vec1)):
        new_vector.append(vec1[i] + vec2[i])

    return new_vector


def subtract_vectors(vec1: List[float], vec2: List[float]) -> List[float]:
    if len(vec1) != len(vec2):
        raise ValueError("vectors must be equal lenght")

    new_vector = []
    for i in range(len(vec1)):
        new_vector.append(vec1[i] - vec2[i])

    return new_vector


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    if len(vec1) != len(vec2):
        raise ValueError("vectors must be equal lenght")

    dot_product = np.dot(vec1, vec2)
    magnitude_vec1 = np.linalg.norm(vec1)
    magnitude_vec2 = np.linalg.norm(vec2)

    if magnitude_vec1 == 0 or magnitude_vec2 == 0:
        return float(0)

    return dot_product / (magnitude_vec1 * magnitude_vec2)
