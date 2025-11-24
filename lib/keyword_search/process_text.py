from pathlib import Path
from typing import List, Dict, Any
import string
from nltk import PorterStemmer

STOPWORDS_PATH = Path("./data/stopwords.txt")

def new_stopwords(stopwords_path: Path) -> Dict[str, Any]:
    with open(stopwords_path, "r") as f:
        stopwords = f.read()
    return {stopword.lower(): None for stopword in stopwords.splitlines()}


def translate_puncs():
    return str.maketrans("", "", string.punctuation)


def remove_stopwords(slist: List[str], stopwords: Dict[str, Any]) -> List[str]:
    return [s for s in slist if s not in stopwords]


def tokenize(s: str) -> List[str]:
    slist = s.split(" ")
    return [s for s in slist if s.strip(" ") != ""]


def clean_text(s: str) -> List[str]:
    lowered = s.lower()
    decoded = lowered.encode().decode('unicode-escape').replace("\n", " ")
    trimmed_puncs = decoded.translate(translate_puncs())
    tokenized = tokenize(trimmed_puncs)
    trim_stopwords = remove_stopwords(tokenized, new_stopwords(STOPWORDS_PATH))
    stemmer = PorterStemmer()
    return [stemmer.stem(s) for s in trim_stopwords]
