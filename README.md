# DocuQuery

**Ask questions about your PDFs and get answers with page citations.**

DocuQuery finds the passages most relevant to a question and has an LLM answer from those passages
only, citing each fact like `[report.pdf, p.4]`. If the documents don't hold the answer, it says so
instead of guessing. An evaluation suite measures how well this works: adding keyword search and a
re-ranker to plain vector search raised answer correctness from 82% to 97% on a 42-question test set.

**Live demo:** _link coming soon_

![DocuQuery answering a question, with the cited passages open](docs/screenshot.png)

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        A[PDF] --> B[Extract text<br/>per page] --> C[Chunk<br/>with overlap] --> D[Embed<br/>MiniLM]
    end
    D --> E[(FAISS<br/>vectors)]
    C --> F[(BM25<br/>keywords)]
    Q[Question] --> E & F
    E & F --> G[Merge by rank<br/>RRF] --> H[Re-rank<br/>cross-encoder] --> I[Generate<br/>Gemini] --> J[Check<br/>citations] --> K[Answer with<br/>page citations]
```

- **Every chunk belongs to one page**, so a citation always points to an exact page.
- **Hybrid search** combines meaning (vectors) with exact words (BM25), using reciprocal rank fusion.
- **Citations are checked in code.** Any that don't match a retrieved passage are removed, and the
  user is told.
- **It degrades gracefully.** With no API key, at a usage limit or during an outage, it shows the best
  matching passages and says why.
- **The LLM is replaceable.** A provider only has to implement one method, `generate(system, prompt)`.

## Results

42 questions on three public documents (96 pages): 36 that the documents answer and 6 that they
don't. The numbers come from [eval/results.md](eval/results.md), and every answer is in
[eval/results.json](eval/results.json).

| Configuration | Hit@1 | Hit@5 | MRR@10 | Faithfulness | Correctness | Missed answers | Correct refusals | Median search time | Median total | p95 total |
|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 58% | 92% | 0.71 | 100% | 82% | 6/36 | 6/6 | 0.01 s | 4.3 s | 26.0 s |
| Hybrid (BM25 + vector) | 67% | 97% | 0.78 | 100% | 89% | 4/36 | 6/6 | 0.01 s | 5.3 s | 15.1 s |
| **Hybrid + re-ranker** (default) | **86%** | **100%** | **0.92** | 100% | **97%** | **1/36** | 6/6 | 0.66 s | 4.7 s | 8.2 s |

**What improved quality, and why.** Almost every error was the system refusing a question that the
documents do answer, so better retrieval was the way to improve it. BM25 helped by matching exact
terms that embeddings blur, such as control codes and names. The re-ranker helped most: it reads the
question and passage together, which moved the right page to first place in 86% of cases instead of
67%. It costs about 0.7 seconds per question, which is small next to the wait for the LLM.

**How far to trust these numbers**

- The test set is small. One question is worth about 3 points, so the step from hybrid to re-ranker
  rests on three questions.
- An LLM graded the answers (`gemini-3.1-flash-lite`, not the model that wrote them). In a separate
  check it caught all 8 answers that had been deliberately falsified and passed both correct ones, but
  reading the graded answers showed it can be lenient: it gave full marks to one that missed a step.
- After the first run, the page labels of seven questions were extended and one ambiguous question was
  reworded. This raised the retrieval scores; correctness did not change.
- Retrieval is scored by page, so a hit means the right page was found, not always the exact sentence.
- Total time is mostly the free Gemini tier, whose speed varies by the minute. The differences in total
  time between configurations are noise.

## Problems worth knowing about

- **A re-ranker that did nothing.** On Apple Silicon every score came back as `NaN`, and sorting by
  `NaN` silently keeps the old order. The cause was memory-mapped weights at misaligned addresses.
  The weights are now copied into aligned memory, and invalid scores raise an error.
- **A crash when FAISS and PyTorch meet on macOS.** Each bundles its own OpenMP runtime. The fix is in
  [`docuquery/__init__.py`](docuquery/__init__.py), with a regression test.
- **Four-minute hangs on networks with broken IPv6.** The client waited for the full timeout on each of
  eight IPv6 addresses, so it now uses IPv4.

## Run it locally

You need Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env    # optional: add a free key from https://aistudio.google.com/apikey
streamlit run app.py
```

The first question takes longer because two small models (about 180 MB) are downloaded. All settings
are listed in [.env.example](.env.example).

**API** (no authentication, so for local use only), with interactive docs at
<http://127.0.0.1:8000/docs>:

```bash
uvicorn api.main:app
curl -F "files=@sample_docs/epa-radon-guide.pdf" http://127.0.0.1:8000/ingest
curl -H "Content-Type: application/json" \
     -d '{"question": "What radon level should I fix my home at?"}' http://127.0.0.1:8000/ask
```

**Tests.** They need no API key and download no models:

```bash
pytest
ruff check .
```

**Evaluation.** Replies are saved, so if a usage limit stops the run, the same command resumes it:

```bash
python -m eval.run_eval                    # full run, needs GEMINI_API_KEY
python -m eval.run_eval --retrieval-only   # search quality only, no key needed
```

## Project structure

```
app.py            Streamlit interface
api/              FastAPI service: /ingest, /ask, /health
docuquery/        ingestion, chunking, embeddings, index, retriever, LLM, citations, pipeline
eval/             question set, metrics, LLM judge, results
sample_docs/      three US government publications (sources in its README)
tests/            unit tests
docs/             deployment guide
```

## Deployment

The app runs free on Streamlit Community Cloud. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Limitations and next steps

- **Scanned PDFs** have no text to extract and are rejected with a message. OCR would fix that.
- **Tables and figures** are flattened to text, so questions about their layout may fail.
- **English only in practice:** the embedding model and stopword list are English. A multilingual model
  is the first step to change that.
- **Each question stands alone:** follow-ups such as "and why is that?" don't use the chat history.
- **Answers arrive all at once.** Streaming would make the wait feel shorter.
- **Privacy:** questions and matching passages are sent to Google, so don't upload confidential files.
