from typing import Dict, List, Literal

from lib.models.movie import Document

Enhancer = Literal["spell", "rewrite", "expand"] | None


def generate_enhance_prompt(query: str, enhance: Enhancer = None):
    match enhance:
        case "spell":
            prompt = f"""Fix any spelling errors in this movie search query.
            Only correct obvious typos. Don't change correctly spelled words.
            Query: "{query}"
            If no errors, return the original query.
            Corrected:"""
        case "rewrite":
            prompt = f"""Rewrite this movie search query to be more specific and searchable.
            Original: "{query}"

            Consider:
            - Common movie knowledge (famous actors, popular films)
            - Genre conventions (horror = scary, animation = cartoon)
            - Keep it concise (under 10 words)
            - It should be a google style search query that's very specific
            - Don't use boolean logic

            Examples:

            - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
            - "movie about bear in london with marmalade" -> "Paddington London marmalade"
            - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

            Rewritten query:"""
        case "expand":
            prompt = f"""Expand this movie search query with related terms.
            Add synonyms and related concepts that might appear in movie descriptions.
            Keep expansions relevant and focused.
            This will be appended to the original query.

            Examples:

            - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
            - "action movie with bear" -> "action thriller bear chase fight adventure"
            - "comedy with bear" -> "comedy funny bear humor lighthearted"

            Query: "{query}"
            """

        case _:
            prompt = ""
    return prompt


Reranker = Literal["individual", "batch"]


def generate_rerank_prompt(query: str, docs: List[Document], rerank: Reranker):
    doc_list_str = [f"doc id: {doc.id}, title: {doc.title}" for doc in docs]
    match rerank:
        case "individual":
            prompt = f"""Rate how well this movie matches the search query.
            Query: "{query}"
            Movie: {docs[0].title} - {docs[0].description}

            Consider:
            - Direct relevance to query
            - User intent (what they're looking for)
            - Content appropriateness

            Rate 0-10 (10 = perfect match).
            Give me ONLY the number in your response, no other text or explanation.

            Score:"""

        case "batch":
            prompt = f"""Rank these movies by relevance to the search query.

            Query: "{query}"

            Movies:
            {doc_list_str}

            Return ONLY the IDs in order of relevance (best match first). Return a valid JSON list, nothing else. For example:

            [75, 12, 34, 2, 1]
            """
        case _:
            prompt = ""
    return prompt


def generate_llm_evaluation(query: str, results: Dict):
    titles = [r["doc"].title for r in results.values()]
    prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

    Query: "{query}"

    Results:
    {" ,".join(titles)}

    Scale:
    - 3: Highly relevant
    - 2: Relevant
    - 1: Marginally relevant
    - 0: Not relevant

    Do NOT give any numbers out than 0, 1, 2, or 3.

    Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

    [2, 0, 3, 2, 0, 1]"""
    return prompt


def generate_llm_answer(query: str, results: Dict):
    titles = [r["doc"].title for r in results.values()]
    prompt = f"""Answer the question or provide information based on the provided documents. This should be tailored to Hoopla users. Hoopla is a movie streaming service.
    Query: {query}

    Documents:
    {" ,".join(titles)}

    Provide a comprehensive answer that addresses the query:"""
    return prompt


def generate_llm_summarise(query: str, results: Dict):
    titles = [r["doc"].title for r in results.values()]
    prompt = f"""
            Provide information useful to this query by synthesizing information from multiple search results in detail.
            The goal is to provide comprehensive information so that users know what their options are.
            Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
            This should be tailored to Hoopla users. Hoopla is a movie streaming service.
            Query: {query}
            Search Results:
            {titles}
            Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
            """
    return prompt


def generate_llm_citations(query: str, results: Dict):
    titles = [r["doc"].title for r in results.values()]
    prompt = f"""Answer the question or provide information based on the provided documents.

        This should be tailored to Hoopla users. Hoopla is a movie streaming service.

        If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

        Query: {query}

        Documents:
        {titles}

        Instructions:
        - Provide a comprehensive answer that addresses the query
        - Cite sources using [1], [2], etc. format when referencing information
        - If sources disagree, mention the different viewpoints
        - If the answer isn't in the documents, say "I don't have enough information"
        - Be direct and informative

        Answer:"""
    return prompt


def generate_llm_qa(query: str, results: Dict):
    titles = [
        f"title: {r['doc']}.title, description: {r['doc'].description}"
        for r in results.values()
    ]
    prompt = f"""Answer the following question based on the provided documents.
        Question: {query}

        Documents:
        {titles}

        General instructions:
        - Answer directly and concisely
        - Use only information from the documents
        - If the answer isn't in the documents, say "I don't have enough information"
        - Cite sources when possible

        Guidance on types of questions:
        - Factual questions: Provide a direct answer
        - Analytical questions: Compare and contrast information from the documents
        - Opinion-based questions: Acknowledge subjectivity and provide a balanced view

        Answer:"""
    return prompt
