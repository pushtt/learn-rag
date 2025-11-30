import json
import os
from argparse import Namespace
from typing import Dict, List

from dotenv import load_dotenv
from google import genai
from google.genai import types

from cli.prompt import (
    Reranker,
    generate_enhance_prompt,
    generate_llm_answer,
    generate_llm_citations,
    generate_llm_evaluation,
    generate_llm_qa,
    generate_llm_summarise,
    generate_rerank_prompt,
)
from lib.models.movie import Document

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY", "No ideas")
print(f"Using key {api_key[:6]}...")


def inject_enhance_prompt(
    query: str, enhance: str | None = None, client=genai.Client(api_key=api_key)
) -> str:
    prompt = generate_enhance_prompt(query, enhance)
    response = client.models.generate_content(
        model="gemini-2.0-flash-001", contents=prompt
    )
    return response.text


def inject_rerank_prompt(
    query: str,
    docs: List[Document],
    rerank: Reranker,
    client=genai.Client(api_key=api_key),
) -> str:
    prompt = generate_rerank_prompt(query, docs, rerank)
    response = client.models.generate_content(
        model="gemini-2.0-flash-001", contents=prompt
    )
    print("New Score:", response.text)
    return response.text


def inject_evaluation_prompt(
    query: str,
    docs: Dict,
    client=genai.Client(api_key=api_key),
) -> List:
    prompt = generate_llm_evaluation(query, docs)
    response = client.models.generate_content(
        model="gemini-2.0-flash-001", contents=prompt
    )
    return list(json.loads(response.text))


def inject_answer_prompt(
    query: str,
    docs: Dict,
    client=genai.Client(api_key=api_key),
) -> str:
    prompt = generate_llm_answer(query, docs)
    response = client.models.generate_content(
        model="gemini-2.0-flash-001", contents=prompt
    )
    return response.text


def inject_summarise_prompt(
    query: str,
    docs: Dict,
    client=genai.Client(api_key=api_key),
) -> str:
    prompt = generate_llm_summarise(query, docs)
    response = client.models.generate_content(
        model="gemini-2.0-flash-001", contents=prompt
    )
    return response.text


def inject_citations_prompt(
    query: str,
    docs: Dict,
    client=genai.Client(api_key=api_key),
) -> str:
    prompt = generate_llm_citations(query, docs)
    response = client.models.generate_content(
        model="gemini-2.0-flash-001", contents=prompt
    )
    return response.text


def inject_qa_prompt(
    query: str,
    docs: Dict,
    client=genai.Client(api_key=api_key),
) -> str:
    prompt = generate_llm_qa(query, docs)
    response = client.models.generate_content(
        model="gemini-2.0-flash-001", contents=prompt
    )
    return response.text


def inject_image_prompt(
    args: Namespace, img, mime, client=genai.Client(api_key=api_key)
):
    system_prompt = """
    Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
    - Synthesize visual and textual information
    - Focus on movie-specific details (actors, scenes, style, etc.)
    - Return only the rewritten query, without any additional commentary
    """
    parts = [
        system_prompt,
        types.Part.from_bytes(data=img, mime_type=mime),
        args.query.strip(),
    ]
    response = client.models.generate_content(
        model="gemini-2.0-flash-001", contents=parts
    )

    print(f"Rewritten query: {response.text.strip()}")
    if response.usage_metadata is not None:
        print(f"Total tokens:    {response.usage_metadata.total_token_count}")

    return


def main():
    prompt = "Why is Boot.dev such a great place to learn about RAG? Use one paragraph maximum."
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.0-flash-001", contents=prompt
    )

    print(response.text)
    print(
        f"""Prompt Tokens: {response.usage_metadata.prompt_token_count}
    Response Tokens: {response.usage_metadata.candidates_token_count}
          """
    )


if __name__ == "__main__":
    main()
