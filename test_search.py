import pytest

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


def test_changing_the_embedding_model_does_not_reuse_old_vectors(tmp_path, monkeypatch):
    cache = tmp_path / "c.json"
    monkeypatch.setattr(app, "embed", lambda t: [[1.0, 2.0]] * len(t))
    embed_with_cache(["x"], cache)
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "another-model")
    monkeypatch.setattr(app, "embed", lambda t: [[3.0, 4.0, 5.0]] * len(t))
    assert embed_with_cache(["x"], cache) == [[3.0, 4.0, 5.0]]


def test_a_damaged_cache_is_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "embed", lambda t: [[1.0]] * len(t))
    cache = tmp_path / "c.json"
    cache.write_text('{"half a fi')
    assert embed_with_cache(["x"], cache) == [[1.0]]
    monkeypatch.setattr(app, "embed", lambda t: pytest.fail("the cache should be used"))
    assert embed_with_cache(["x"], cache) == [[1.0]]
    assert [f.name for f in tmp_path.iterdir()] == ["c.json"]


def test_hidden_and_downloaded_folders_are_not_searched(tmp_path):
    for name in ("notes.md", "MORE.TXT", ".venv/licence.txt", "web/node_modules/lib/readme.md", ".hidden.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("text")
    assert sorted(name for name, _ in load(tmp_path)) == ["MORE.TXT", "notes.md"]


def test_top_sets_the_number_of_results(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.md").write_text("\n\n".join(f"Router tip {n}" for n in range(8)))
    monkeypatch.setattr(app, "embed", lambda t: [[1.0]] * len(t))
    for extra, count in ([], 5), (["--top", "7"], 7):
        monkeypatch.setattr("sys.argv", ["search.py", str(tmp_path), "router", *extra])
        app.main()
        assert capsys.readouterr().out.count("a.md") == count
    monkeypatch.setattr("sys.argv", ["search.py", str(tmp_path), "router", "--top", "0"])
    with pytest.raises(ValueError):
        app.main()


def test_a_heading_is_kept_with_the_text_below_it(tmp_path):
    (tmp_path / "a.md").write_text("# Router\n\nHold the\nbutton.\n\nWait.")
    assert load(tmp_path) == [("a.md", "# Router Hold the button."), ("a.md", "Wait.")]


def test_words_only_needs_no_model(tmp_path, monkeypatch, capsys):
    import search as app
    (tmp_path / "a.md").write_text("Hold the reset button.\n\nFeed the cat.", encoding="utf-8")
    for name in ("embed", "embed_with_cache"):
        monkeypatch.setattr(app, name, lambda *a: (_ for _ in ()).throw(AssertionError("the model was called")))
    monkeypatch.setattr("sys.argv", ["search.py", str(tmp_path), "reset", "--words"])
    app.main()
    out = capsys.readouterr().out
    assert "reset button" in out and "cat" not in out and not (tmp_path / ".search-cache.json").exists()
    monkeypatch.setattr("sys.argv", ["search.py", str(tmp_path), "zebra", "--words"])
    app.main()
    assert "Nothing found" in capsys.readouterr().out


def test_a_search_can_be_limited_to_some_files(tmp_path, monkeypatch, capsys):
    (tmp_path / "Router.md").write_text("reset one", encoding="utf-8")
    (tmp_path / "printer.md").write_text("reset two", encoding="utf-8")
    embedded = []
    monkeypatch.setattr(app, "embed", lambda texts: embedded.extend(texts) or [[1.0, 0.0] for _ in texts])
    for extra in ([], ["--words"]):
        monkeypatch.setattr("sys.argv", ["search.py", str(tmp_path), "reset", "--in", "router", "--top", "3", *extra])
        app.main()
        out = capsys.readouterr().out
        assert "reset one" in out and "reset two" not in out
    assert "search_document: reset two" in embedded  # the cache still covers every file
    monkeypatch.setattr("sys.argv", ["search.py", str(tmp_path), "reset", "--in", "zebra"])
    with pytest.raises(ValueError, match="No file has 'zebra'"):
        app.main()


def test_accents_and_vowel_marks_make_no_difference():
    assert app.words("Café Zürich") == app.words("cafe zurich") == ["cafe", "zurich"]
    assert app.words("کِتاب") == app.words("کتاب")


def test_results_say_on_which_line_they_start(tmp_path):
    (tmp_path / "a.md").write_text("# Router\n\nFirst part.\n\n\nReset the\nrouter now.\n")
    assert [app.line_of(tmp_path, *p) for p in load(tmp_path)] == [1, 6]


def test_quoted_phrases_must_be_present(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.md").write_text("Hold the Reset  button.\n\nThe button does a reset.")
    run = lambda query: (monkeypatch.setattr("sys.argv", ["search.py", str(tmp_path), query, "--words"]), app.main(), capsys.readouterr().out)[2]
    assert "Hold" in run('"reset button"') and "does a reset" not in run('"reset button"')
    assert "Nothing found" in run('"button reset"')


def test_words_with_a_minus_are_left_out(tmp_path, monkeypatch, capsys):
    assert app.unwanted("error E-204 -printer -Café") == ("error E-204", {"printer", "cafe"})
    (tmp_path / "a.md").write_text("Error in the printer.\n\nError in the router.")
    monkeypatch.setattr("sys.argv", ["search.py", str(tmp_path), "error -printer", "--words"])
    app.main()
    out = capsys.readouterr().out
    assert "router" in out and "printer" not in out


def test_other_kinds_of_notes_are_read(tmp_path):
    for name in ("a.rst", "b.ORG", "c.markdown", "d.pdf"):
        (tmp_path / name).write_text(name)
    assert [name for name, _ in load(tmp_path)] == ["a.rst", "b.ORG", "c.markdown"]


def test_results_as_json(tmp_path, monkeypatch, capsys):
    import json
    (tmp_path / "a.md").write_text("One.\n\nReset the router.")
    for query, expected in (("router", [{"file": "a.md", "line": 3, "text": "Reset the router."}]), ("zebra", []), ('"no such"', [])):
        monkeypatch.setattr("sys.argv", ["search.py", str(tmp_path), query, "--words", "--json"])
        app.main()
        assert json.loads(capsys.readouterr().out) == expected


def test_only_recent_files(tmp_path, monkeypatch, capsys):
    import os
    import time
    for name in ("old.md", "new.md"):
        (tmp_path / name).write_text("reset the router", encoding="utf-8")
    long_ago = time.time() - 30 * 86_400
    os.utime(tmp_path / "old.md", (long_ago, long_ago))
    import search as app
    monkeypatch.setattr("sys.argv", ["search.py", str(tmp_path), "router", "--words", "--days", "7"])
    app.main()
    out = capsys.readouterr().out
    assert "new.md" in out and "old.md" not in out
