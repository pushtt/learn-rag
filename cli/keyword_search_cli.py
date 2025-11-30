#!/usr/bin/env -S uv run --script

import argparse

from lib.keyword_search.config import BM25_B, BM25_K1
from lib.keyword_search.inverted_index import InvertedIndex
from lib.keyword_search.search_with_query import search_title
from lib.models.movie import MOVIE_PATH, load_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.add_parser("build", help="Build inverted index")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    idf_parser = subparsers.add_parser("idf", help="Inverse Document Frequency")
    idf_parser.add_argument("term", help="Term related Inverse Document Frequency")

    tf_parser = subparsers.add_parser("tf", help="Build inverted index")
    tf_parser.add_argument("doc_id", type=int, help="Tf in docId")
    tf_parser.add_argument("term", type=str, help="Tf for term in docId")

    tfidf_parser = subparsers.add_parser("tfidf", help="Inverse Document Frequency")
    tfidf_parser.add_argument(
        "doc_id", type=int, help="Term related Inverse Document Frequency"
    )
    tfidf_parser.add_argument(
        "term", type=str, help="Term related Inverse Document Frequency"
    )

    bm25_tf_parser = subparsers.add_parser(
        "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument(
        "k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter"
    )
    bm25_tf_parser.add_argument(
        "b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 B parameter"
    )

    bm25_idf_parser = subparsers.add_parser(
        "bm25idf", help="Get BM25 IDF score for a given term"
    )
    bm25_idf_parser.add_argument(
        "term", type=str, help="Term to get BM25 IDF score for"
    )

    bm25search_parser = subparsers.add_parser(
        "bm25search", help="Search movies using full BM25 scoring"
    )
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument(
        "--limit", type=str, default=5, help="Limit search query"
    )

    args = parser.parse_args()

    movies = load_documents(MOVIE_PATH)
    inverted_index = InvertedIndex()

    match args.command:
        case "search":
            inverted_index.load()
            print(f"Searching for: {args.query}")
            found = search_title(args.query, inverted_index)
            for idx, f in enumerate(found, start=1):
                print(f"{idx}. {f.title}")

        case "build":
            inverted_index.build(movies)
            inverted_index.save()

        case "tf":
            inverted_index.load()
            tf_count = inverted_index.get_tf(args.doc_id, args.term)
            print(f"Term frequency for {args.term} in {args.doc_id}: ", tf_count)

        case "idf":
            inverted_index.load()
            idf = inverted_index.get_idf(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")

        case "tfidf":
            inverted_index.load()
            tf_idf = inverted_index.get_tfidf(args.doc_id, args.term)
            print(
                f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}"
            )

        case "bm25idf":
            inverted_index.load()
            bm25idf = inverted_index.get_bm25_idf(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")

        case "bm25tf":
            inverted_index.load()
            bm25tf = inverted_index.get_bm25_tf(args.doc_id, args.term, args.k1, args.b)
            print(
                f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25tf:.2f}"
            )

        case "bm25search":
            inverted_index.load()
            top_searched_docs = inverted_index.bm25_search(args.query, args.limit)
            for doc_id, bm25_scores in top_searched_docs.items():
                print(
                    f"({doc_id}) {inverted_index.docmap[doc_id].title} - Score: {bm25_scores:.2f}"
                )

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
