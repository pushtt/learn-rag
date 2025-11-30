import argparse
import json
import time

from sentence_transformers import CrossEncoder

from cli.test_gemini import (
    inject_enhance_prompt,
    inject_evaluation_prompt,
    inject_rerank_prompt,
)
from lib.hybrid_search.search import hybrid_search, rrf_search
from lib.models import movie
from lib.utils import normalize


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    command = parser.add_subparsers(dest="command", help="Available commands")

    normalise_command = command.add_parser("normalize", help="normalize scores")
    normalise_command.add_argument(
        "number", type=float, nargs="+", help="number to normalize"
    )

    weighted_search_command = command.add_parser(
        "weighted-search", help="normalize scores"
    )

    weighted_search_command.add_argument("query", type=str, help="Query")
    weighted_search_command.add_argument(
        "--alpha", type=float, default=0.5, help="tuning alpha"
    )
    weighted_search_command.add_argument("--limit", type=int, default=5, help="limit")

    rrf_search_command = command.add_parser("rrf-search", help="rrf search")
    rrf_search_command.add_argument("query", type=str, help="Query")
    rrf_search_command.add_argument(
        "--k", type=int, default=60, help="tuning parameter k"
    )
    rrf_search_command.add_argument(
        "--limit", type=int, default=5, help="results limit"
    )
    rrf_search_command.add_argument(
        "--enhance",
        type=str,
        choices=["spell", "rewrite", "expand"],
        help="query enhancement method",
    )

    rrf_search_command.add_argument(
        "--rerank-method",
        type=str,
        choices=["individual", "batch", "cross_encoder"],
        help="query enhancement method",
    )

    rrf_search_command.add_argument(
        "--evaluate",
        action="store_true",
        help="evaluate using LLM",
    )

    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalized_nums = normalize(args.number)
            for n in normalized_nums:
                print(f"* {n:.4f}")

        case "weighted-search":
            hybrid_search(args.query, args.alpha, args.limit)

        case "rrf-search":
            results = {}
            if args.enhance:
                enhanced_query = inject_enhance_prompt(args.query, enhance=args.enhance)
                print(
                    f"Enhanced query ({args.enhance}): '{args.query}' -> '{enhanced_query}'\n"
                )
                results = rrf_search(enhanced_query, args.k, args.limit)

            results = rrf_search(args.query, args.k, args.limit * 5)
            if args.evaluate:
                evals = inject_evaluation_prompt(args.query, results)
                eval_map = list(zip([v["doc"].title for v in results.values()], evals))
                for idx, (r, v) in enumerate(eval_map, start=1):
                    print(f"{idx}. {r}. {v}/3")
                return
            pairs = []
            match args.rerank_method:
                case "individual":
                    for k, v in results.items():
                        results[k]["rerank_score"] = int(
                            inject_rerank_prompt(
                                args.query, [v["doc"]], args.rerank_method
                            )
                        )
                        time.sleep(3)
                case "batch":
                    docs = [r["doc"] for r in results.values()]
                    result_str = inject_rerank_prompt(
                        args.query, docs, args.rerank_method
                    )
                    ranked_docs = json.loads(result_str)
                    for idx, r in enumerate(ranked_docs, start=1):
                        results[r]["rerank_score"] = idx

                case "cross_encoder":
                    for v in results.values():
                        pairs.append(
                            [
                                args.query,
                                f"{v["doc"].title} - {v["doc"]}",
                            ]
                        )
                    cross_encoder = CrossEncoder(
                        "cross-encoder/ms-marco-TinyBERT-L2-v2"
                    )
                    # scores is a list of numbers, one for each pair
                    scores = cross_encoder.predict(pairs)
                    new_scores = dict(zip([k for k in results], scores))
                    for r in results:
                        results[r]["rerank_score"] = new_scores[r] * (-1)

            sorted_results = dict(
                sorted(results.items(), key=lambda x: x[1]["rerank_score"])[
                    : args.limit
                ]
            )

            doc_map = movie.load_document_map(movie.MOVIE_PATH)
            for idx, (r, v) in enumerate(sorted_results.items(), start=1):
                print(f"{idx}. {doc_map[r].title}")
                print(f"Rerank Score:{v["rerank_score"]}")
                print(f"RFF Score:{v["rrf_score"]}")
                print(f"BM25: {v["bm25_rank"]}, Semantic: {v["semantic_rank"]}")
                print(f"{doc_map[r].description[:100]}]")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
