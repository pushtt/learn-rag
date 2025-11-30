import argparse

from lib.hybrid_search.search import rrf_search
from lib.models.evaluation import GOLDEN_DATASET_PATH, load_golden_datasets


def main():
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )
    args = parser.parse_args()
    limit = args.limit

    docs = load_golden_datasets(GOLDEN_DATASET_PATH)
    print(f"k = {limit}")

    for d in docs:
        results = rrf_search(d.query, 60, limit)
        retrieved_titles = [r["doc"].title for r in results.values()]

        total_relevant = len(d.relevant_docs)
        relevant_retrieved = sum(
            1 for title in retrieved_titles if title in d.relevant_docs
        )

        relevant_titles = [
            title for title in retrieved_titles if title in d.relevant_docs
        ]

        # Avoid division by zero
        recall = relevant_retrieved / total_relevant
        precision = relevant_retrieved / len(
            retrieved_titles
        )  # Precision@k uses k, not actual retrieved count

        f1 = 2 * (precision * recall) / (precision + recall)

        print(f"- Query: {d.query}")
        print(f"- F1 Score: {f1:.4f}")
        print(f"- Recall@{limit}: {recall:.4f}")
        print(f"- Precision@{limit}: {precision:.4f}")
        print(f"- Retrieved: {relevant_titles}")
        print(f"- Relevant: {list(d.relevant_docs)}")


if __name__ == "__main__":
    main()
