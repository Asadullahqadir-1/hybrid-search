import search as app
from search import BM25, embed_with_cache, fuse, load, search

TEXTS = ["Error E4021 means the printer is out of paper", "How to feel less tired in the morning", "Cooking rice"]


def test_keywords_prefer_rare_words():
    scores = BM25(["the cat", "the dog", "the the the"]).scores("the dog")
    assert scores.index(max(scores)) == 1


def test_both_kinds_of_match_are_found():
    vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert search(TEXTS, vectors, "E4021", [0.1, 0.1, 0.2])[0] == 0       # an exact code
    assert search(TEXTS, vectors, "sleepy at dawn", [0, 1, 0])[0] == 1    # no words in common


def test_fusion_rewards_agreement():
    assert fuse([[1, 2, 3], [2, 3, 1]])[0] == 2


def test_load_and_cache(tmp_path, monkeypatch):
    (tmp_path / "a.md").write_text("First part.\n\nSecond\npart.")
    assert load(tmp_path) == [("a.md", "First part."), ("a.md", "Second part.")]
    calls = []
    monkeypatch.setattr(app, "embed", lambda t: calls.append(len(t)) or [[1.0]] * len(t))
    cache = tmp_path / "c.json"
    embed_with_cache(["x", "y"], cache)
    embed_with_cache(["x", "y", "z"], cache)
    assert calls == [2, 1]
