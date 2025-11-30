import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

GOLDEN_DATASET_PATH = Path("./data/golden_dataset.json")


@dataclass
class TestCase:
    query: str
    relevant_docs: List[str]


def load_golden_datasets(doc_path: Path) -> List[TestCase]:
    with open(doc_path, "r") as f:
        golden_datasets_json = json.load(f)

    golden_datasets = golden_datasets_json.get("test_cases", [])
    return [TestCase(**m) for m in golden_datasets]
