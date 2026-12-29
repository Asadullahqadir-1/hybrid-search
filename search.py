"""Usage: python search.py FOLDER "your question" [--top 10] [--words] [--in router] [--json]
--words searches by keywords only: quick, and it needs no model.
Put "two words" in double quotes inside the question to find only text with exactly those words.
Write -word in the question to leave out text with that word.
--in searches only files with this text in their name or folder.
--days 7 searches only files that changed in the last 7 days."""
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

from llm import embed, embed_model, run_cli


def words(text: str) -> list[str]:
    """Lower case and without accents, so that "cafe" finds "café". Arabic and Urdu vowel marks are ignored too."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return re.findall(r"\w+", plain)


class BM25:
    """Classic keyword ranking: rare words count more, long passages count less."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(words(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / len(texts) or 1
        self.df = Counter(w for d in self.docs for w in d)
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        n, result = len(self.docs), []
        for doc, length in zip(self.docs, self.lengths):
            score = 0.0
            for w in set(words(query)):
                tf = doc[w]
                if tf:
                    idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    score += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.average))
            result.append(score)
        return result


def phrases(query: str) -> list[list[str]]:
    return [found for phrase in re.findall(r'"([^"]+)"', query) if (found := words(phrase))]


def has_all(text: str, wanted: list[list[str]]) -> bool:
    """True if every phrase is in the text, word for word."""
    joined = f" {' '.join(words(text))} "
    return all(f" {' '.join(phrase)} " in joined for phrase in wanted)


def unwanted(query: str) -> tuple[str, set[str]]:
    """Take words such as -printer out of the question. The hyphen in "E-204" is left alone."""
    out = re.findall(r"(?<!\S)-(\w+)", query)
    return re.sub(r"(?<!\S)-\w+", " ", query).strip(), {w for word in out for w in words(word)}


def cosine(a: list[float], b: list[float]) -> float:
    size = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


def ranking(scores: list[float], minimum: float = float("-inf")) -> list[int]:
    return [i for i in sorted(range(len(scores)), key=lambda i: -scores[i]) if scores[i] > minimum]


def fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: uses positions only, so the two kinds of score need not be comparable."""
    total = Counter()
    for order in rankings:
        for position, item in enumerate(order, 1):
            total[item] += 1 / (k + position)
    return [item for item, _ in total.most_common()]


def search(texts: list[str], vectors: list[list[float]], query: str, query_vector: list[float], top: int = 5) -> list[int]:
    by_word = ranking(BM25(texts).scores(query), minimum=0)
    by_meaning = ranking([cosine(v, query_vector) for v in vectors])
    return fuse([by_word, by_meaning])[:top]


TYPES = (".txt", ".md", ".markdown", ".rst", ".org")


def skipped(path: Path) -> bool:
    """Hidden folders such as .git and .venv, and node_modules, hold other people's files, not your notes."""
    return any(part.startswith(".") or part == "node_modules" for part in path.parts)


def passages(text: str) -> list[str]:
    """The paragraphs of a file, each with the headings right above it. A heading alone answers nothing."""
    result, headings = [], []
    for paragraph in filter(None, (p.strip() for p in re.split(r"\n\s*\n", text))):
        headings.append(" ".join(paragraph.split()))
        if not all(re.match(r"#{1,6}\s", line) for line in paragraph.splitlines()):
            result.append(" ".join(headings))
            headings = []
    return result + ([" ".join(headings)] if headings else [])


def line_of(folder: Path, name: str, passage: str) -> int:
    """The line where a passage starts, so you can go straight to it."""
    lines = (folder / name).read_text(encoding="utf-8", errors="replace").splitlines()
    wanted = passage.split()
    for number, line in enumerate(lines, 1):
        if line.strip() and " ".join(" ".join(lines[number - 1:]).split()[:len(wanted)]) == " ".join(wanted):
            return number
    return 1


def load(folder: Path) -> list[tuple[str, str]]:
    """Every paragraph of every note, with its file name."""
    return [(str(path.relative_to(folder)), text)
            for path in sorted(folder.rglob("*"))
            if path.suffix.lower() in TYPES and path.is_file() and not skipped(path.relative_to(folder))
            for text in passages(path.read_text(encoding="utf-8", errors="replace"))]


def changed_since(folder: Path, names: set[str], days: float, now: float) -> set[str]:
    return {name for name in names if (folder / name).stat().st_mtime >= now - days * 86_400}


def embed_with_cache(texts: list[str], cache_file: Path) -> list[list[float]]:
    """Unchanged paragraphs are not embedded again."""
    try:
        cache = json.loads(cache_file.read_text())
    except (FileNotFoundError, ValueError):
        cache = {}  # missing or damaged: the vectors can always be made again
    # Vectors from different models cannot be compared, so the model is part of the key.
    keys = [hashlib.sha256(f"{embed_model()}\0{t}".encode()).hexdigest() for t in texts]
    missing = list({k: t for k, t in zip(keys, texts) if k not in cache}.items())
    for i in range(0, len(missing), 50):
        batch = missing[i:i + 50]
        cache.update(zip((k for k, _ in batch), embed(["search_document: " + t for _, t in batch])))
    # Write a new file, then swap it in, so stopping halfway cannot damage the old one
    new = cache_file.with_suffix(".tmp")
    new.write_text(json.dumps({k: cache[k] for k in set(keys)}))
    os.replace(new, cache_file)
    return [cache[k] for k in keys]


def main():
    by_words_only = "--words" in sys.argv[2:]
    as_json = "--json" in sys.argv[2:]
    args = [a for a in sys.argv[1:] if a not in ("--words", "--json")]
    part = ""
    if "--in" in args[2:-1]:
        at = args.index("--in", 2)
        part, args = args[at + 1].lower(), args[:at] + args[at + 2:]
    days = None
    if "--days" in args[2:-1]:
        at = args.index("--days", 2)
        days, args = args[at + 1], args[:at] + args[at + 2:]
        if not days.isdecimal() or int(days) < 1:
            raise ValueError("--days must be a number, 1 or more.")
    if len(args) not in (2, 4) or (len(args) == 4 and args[2] != "--top"):
        sys.exit(__doc__)
    folder, query, top = Path(args[0]), args[1], args[3] if len(args) == 4 else "5"
    if not top.isdecimal() or int(top) < 1:
        raise ValueError("--top must be a number, 1 or more.")
    query, banned = unwanted(query)
    if not query.strip():
        raise ValueError("Type a question.")
    passages = load(folder)
    if not passages:
        raise ValueError(f"No files with text were found there. Their names must end in {', '.join(TYPES)}.")
    every = [t for _, t in passages]  # the cache always covers the whole folder, so --in does not empty it
    if part:
        passages = [p for p in passages if part in p[0].lower()]
        if not passages:
            raise ValueError(f"No file has '{part}' in its name.")
    if days:
        fresh = changed_since(folder, {name for name, _ in passages}, int(days), time.time())
        passages = [p for p in passages if p[0] in fresh]
        if not passages:
            raise ValueError(f"No file changed in the last {days} day(s).")
    passages = [p for p in passages if has_all(p[1], phrases(query)) and not banned & set(words(p[1]))]
    if not passages:
        print("[]" if as_json else "Nothing found. The quotes or the words with a minus leave out everything.")
        return
    texts = [t for _, t in passages]
    if by_words_only:
        found = ranking(BM25(texts).scores(query), minimum=0)[:int(top)]
    else:
        known = dict(zip(every, embed_with_cache(every, folder / ".search-cache.json")))
        vectors = [known[t] for t in texts]
        found = search(texts, vectors, query, embed(["search_query: " + query])[0], int(top))
    if as_json:
        print(json.dumps([{"file": passages[i][0], "line": line_of(folder, passages[i][0], texts[i]), "text": texts[i]}
                          for i in found], indent=2, ensure_ascii=False))
        return
    if not found:
        print("Nothing found. Try other words.")
    for rank, i in enumerate(found, 1):
        print(f"{rank}. {passages[i][0]}:{line_of(folder, passages[i][0], texts[i])}\n   {texts[i][:300]}\n")


if __name__ == "__main__":
    run_cli(main)
