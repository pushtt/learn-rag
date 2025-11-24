import argparse

from lib.semantic_search.search import (
    chunk,
    embed_chunks,
    embed_query_text,
    embed_text,
    search_chunks,
    search_semantic,
    semantic_chunk,
    verify_embeddings,
    verify_model,
)


def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparser = parser.add_subparsers(dest="command", help="available commands")
    subparser.add_parser("verify", help="verify model")
    subparser.add_parser("verify_embeddings", help="verify embeddings")

    embed_query_subparser = subparser.add_parser(
        "embedquery", help="generating embedding for a query"
    )
    embed_query_subparser.add_argument("query", help="a query to embed")

    embed_text_subparser = subparser.add_parser(
        "embed_text", help="generate embedding for a text"
    )
    embed_text_subparser.add_argument("text", help="a text to embed")

    chunk_query_subparser = subparser.add_parser("chunk", help="chunk a text")
    chunk_query_subparser.add_argument("text", help="text to chunk")
    chunk_query_subparser.add_argument(
        "--chunk-size", type=int, default=200, help="set chunk size"
    )
    chunk_query_subparser.add_argument(
        "--overlap", type=int, default=0, help="overlap between chunks"
    )

    semantic_chunk_query_subparser = subparser.add_parser(
        "semantic_chunk", help="semantic_chunk a text"
    )
    semantic_chunk_query_subparser.add_argument("text", help="text to semantic chunk")
    semantic_chunk_query_subparser.add_argument(
        "--max-chunk-size", type=int, default=4, help="max semantic chunk size"
    )
    semantic_chunk_query_subparser.add_argument(
        "--overlap", type=int, default=0, help="overlap between semantic chunks"
    )

    embed_chunks_subparser = subparser.add_parser("embed_chunks", help="embed chunks")

    search_chunks_subparser = subparser.add_parser(
        "search_chunked", help="search a query in chunks"
    )
    search_chunks_subparser.add_argument("query", type=str, help="a query to embed")
    search_chunks_subparser.add_argument(
        "--limit", type=int, default=5, help="top x search"
    )

    search_query_subparser = subparser.add_parser("search", help="search a query")
    search_query_subparser.add_argument("query", type=str, help="a query to embed")
    search_query_subparser.add_argument(
        "--limit", type=int, default=5, help="top x search"
    )
    args = parser.parse_args()

    match args.command:

        case "verify":
            verify_model()

        case "verify_embeddings":
            verify_embeddings()

        case "embed_text":
            embed_text(args.text)

        case "embedquery":
            embed_query_text(args.query)

        case "search":
            search_semantic(args.query, args.limit)

        case "chunk":
            chunks = chunk(args.text, args.chunk_size, args.overlap)
            print(f"Chunking {len(args.text)} characters")
            for idx, c in enumerate(chunks, start=1):
                print(f"{idx}. {c}")

        case "semantic_chunk":
            chunks = semantic_chunk(args.text, args.max_chunk_size, args.overlap)
            print(f"Semantically chunking {len(args.text)} characters")
            for idx, c in enumerate(chunks, start=1):
                print(f"{idx}. {c}")

        case "embed_chunks":
            embed_chunks()

        case "search_chunked":
            search_chunks(args.query, args.limit)
        case _:
            parser.print_help()
    return


if __name__ == "__main__":
    main()
