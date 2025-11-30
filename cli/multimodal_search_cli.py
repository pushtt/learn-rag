import argparse

from lib.multimodal_search.search import search_image, verify_image_embedding


def main():
    parser = argparse.ArgumentParser()
    command = parser.add_subparsers(dest="command", help="command")

    verify_command = command.add_parser("verify_image_embedding", help="check model")
    verify_command.add_argument("image_path", type=str, help="image path")

    image_search_command = command.add_parser("image_search", help="search image")
    image_search_command.add_argument("image_path", type=str, help="image path")

    args = parser.parse_args()

    match args.command:
        case "verify_image_embedding":
            verify_image_embedding(args.image_path)

        case "image_search":
            results = search_image(args.image_path)
            for idx, r in enumerate(results, start=1):
                print(f"{idx}. {r['title']} (similarity: {r['score']:.3f})")
                print(f"{r['description'][:100]}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
