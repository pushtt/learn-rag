import pickle
from pathlib import Path
from typing import Any, Dict, List


def normalize(nums: List[float]) -> List[float]:
    min_num = min(nums)
    max_num = max(nums)
    if (max_num - min_num) == 0:
        return [1]

    return [(num - min_num) / (max_num - min_num) for num in nums]


def save_pickle(obj: Any, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path) -> Dict:
    if not path.is_file():
        return {}

    with open(path, "rb") as f:
        return pickle.load(f)
