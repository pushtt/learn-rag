import argparse
import mimetypes

from cli.test_gemini import inject_image_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, help="user provided image")
    parser.add_argument("--query", type=str, help="user query")

    args = parser.parse_args()

    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"
    with open("./data/paddington.jpeg", "rb") as f:
        img = f.read()

    inject_image_prompt(args, img, mime)


if __name__ == "__main__":
    main()
