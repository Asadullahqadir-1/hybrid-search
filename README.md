# Hybrid Search

Searches your notes by exact words and by meaning, then combines both rankings.

Runs on your own computer with a free local model. No API key, no paid service.

## Set up

Install [Ollama](https://ollama.com) and Python 3.11 or newer, then:

```
ollama create local-ai -f Modelfile
ollama pull nomic-embed-text
pip install -r requirements.txt
```

If your computer is slow, set the environment variable `OLLAMA_TIMEOUT` to the number of seconds to wait
for a reply. Without it, that is 300.

## Use it

```
python search.py example-notes "error E-204" --words      # keywords only, no model needed
python search.py example-notes "my internet is slow"
python search.py ./notes "how do I reset the router"
python search.py ./notes "how do I reset the router" --top 10
python search.py ./notes 'the "reset button"'      # only text with exactly these two words
python search.py ./notes "error -printer"          # leaves out text about the printer
python search.py ./notes "reset" --in router      # only files with "router" in the name
python search.py ./notes "reset" --days 7         # only files changed in the last week
```

Add `--json` to use the results in another program.

## How it works

1. Files are split into paragraphs, and each is turned into a vector by a local model.
2. **BM25**, written from scratch here, finds exact words, names and codes.
3. **Vector search** finds the same idea in different words.
4. **Reciprocal rank fusion** merges the two lists by position.

## Limits

- It reads `.txt`, `.md`, `.markdown`, `.rst` and `.org` files.
- Built for a folder of notes, not millions of documents: every passage is compared.
- It writes a cache file, `.search-cache.json`, in the folder you search.
- The automated tests (`pytest`) use a stand-in for the model. Answer quality with a real model
  has not been measured.
