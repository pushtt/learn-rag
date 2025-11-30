from typing import List

from lib.keyword_search.inverted_index import InvertedIndex
from lib.keyword_search.process_text import clean_text
from lib.models.movie import Document


def get_doc_from_title(
    query: str, inverted_index: InvertedIndex
) -> tuple[bool, List[int]]:

    found = False
    clean_query = clean_text(query)

    doc_ids = []
    for c in clean_query:
        if c not in inverted_index.index:
            continue

        if inverted_index.index[c]:
            found = True
            doc_ids.extend(inverted_index.index[c])

    return found, list(set(doc_ids))


def search_title(query: str, inverted_index: InvertedIndex) -> List[Document]:
    found, doc_ids = get_doc_from_title(query, inverted_index)
    if not found:
        return []

    return [inverted_index.docmap[doc_id] for doc_id in doc_ids]
