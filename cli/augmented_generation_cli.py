import argparse

from cli.test_gemini import (
    inject_answer_prompt,
    inject_citations_prompt,
    inject_qa_prompt,
    inject_summarise_prompt,
)
from lib.hybrid_search.search import rrf_search


def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarise_parser = subparsers.add_parser("summarize", help="summarise results")

    summarise_parser.add_argument("query", type=str, help="search query for summary")
    summarise_parser.add_argument(
        "--limit", type=int, default=5, help="search query for summary"
    )

    citations_parser = subparsers.add_parser(
        "citations", help="Add citations when summarising documents"
    )

    citations_parser.add_argument("query", type=str, help="search query for summary")
    citations_parser.add_argument(
        "--limit", type=int, default=5, help="search query for summary"
    )

    question_parser = subparsers.add_parser(
        "question", help="Add question when summarising documents"
    )

    question_parser.add_argument("query", type=str, help="search query for summary")
    question_parser.add_argument(
        "--limit", type=int, default=5, help="search query for summary"
    )

    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query
            results = rrf_search(query, k=60, limit=5)
            print("Search Results:")
            for r in results.values():
                print(f"- {r["doc"].title}")
            print("RAG Response:")
            print(inject_answer_prompt(args.query, results))

        case "summarize":
            query = args.query
            limit = args.limit
            results = rrf_search(query, k=60, limit=limit)
            print("Search Results:")
            for r in results.values():
                print(f"- {r["doc"].title}")
            print("LLM Summary:")
            print(inject_summarise_prompt(args.query, results))

        case "citations":
            query = args.query
            limit = args.limit
            results = rrf_search(query, k=60, limit=limit)
            print("Search Results:")
            for r in results.values():
                print(f"- {r["doc"].title}")
            print("LLM Summary:")
            print(inject_citations_prompt(args.query, results))

        case "question":
            query = args.query
            limit = args.limit
            results = rrf_search(query, k=60, limit=limit)
            print("Search Results:")
            for r in results.values():
                print(f"- {r["doc"].title}")
            print("Answer")
            print(inject_qa_prompt(args.query, results))

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
