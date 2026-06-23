# GraphRAG Knowledge Engine

A working implementation of Microsoft's GraphRAG pattern — combining a knowledge
graph with LLM-powered extraction and summarization to answer questions that
standard vector-search RAG cannot. Built entirely on free infrastructure: no
paid API keys, no GPU requirements, no cost to run.

## The problem this solves

Standard RAG (chunk → embed → similarity search → stuff into prompt) is good
at answering **local** questions — "what does this one paragraph say about X."
It fails at **global** questions — "what are the recurring themes across these
50 documents" — because the answer isn't in any single chunk; it's distributed
across many chunks, and no embedding similarity search can assemble that on
its own.

GraphRAG fixes this with a two-stage approach:

1. **At ingestion time**, an LLM extracts entities (companies, people,
   products) and typed relationships between them from each document, building
   a knowledge graph. Entities that appear in multiple documents become
   **cross-document anchors** — the hinge points that let the system reason
   across sources instead of within just one.
2. **Community detection** (Louvain clustering) groups densely-connected
   entities, and an LLM pre-summarizes each cluster *once, at ingestion time*.
   When a global question comes in, the system synthesizes across these
   pre-built summaries instead of re-reading every document — this is what
   makes global queries tractable.

The system supports two distinct query modes:
- **Local query**: embed/match the question to anchor entities, traverse the
  graph 2 hops outward, answer from that subgraph. Good for specific,
  relationship-shaped questions ("how does X depend on Y").
- **Global query**: synthesize across all community summaries. Good for broad,
  thematic questions ("what risks recur across this corpus").

## Architecture

```
Documents (data.py)
       │
       ▼
┌─────────────────────┐
│  Extraction          │  LLM reads each doc, extracts entities +
│  (extractor.py)       │  typed relationships as JSON
└──────────┬───────────┘
           │
           ▼
┌─────────────────────┐
│  Graph construction   │  Entities merged across documents by canonical
│  (graph.py)            │  ID — this is where cross-document anchors emerge
└──────────┬───────────┘
           │
           ▼
┌─────────────────────┐
│  Community detection  │  Louvain clustering (networkx, no LLM call) +
│  + summarization       │  singleton-merge pass + LLM summary per cluster
│  (graph.py)             │
└──────────┬───────────┘
           │
     ┌─────┴──────┐
     ▼            ▼
┌─────────┐  ┌──────────┐
│  Local   │  │  Global   │   query.py — both ask the LLM to answer,
│  query   │  │  query    │   but from fundamentally different context
└─────────┘  └──────────┘
```

## Stack and why each piece was chosen

| Component | Choice | Why |
|---|---|---|
| LLM | Ollama Cloud (`gpt-oss:20b-cloud`) | Free tier, no API key billing, no local GPU/VRAM constraints |
| Graph | `networkx` (in-memory) | Zero setup; sufficient for demo scale (tens of documents) |
| Community detection | Louvain (`networkx`) | Runs locally, no LLM call needed, deterministic given a seed |
| Dataset | Real financial news articles (`ashraq/financial-news-articles`, via Hugging Face) | See "Why this dataset" below |

### Why this dataset, specifically

This went through three iterations, and the reasoning behind each pivot is
itself part of the engineering story:

1. **Started with synthetic data** — hand-written earnings-call snippets for
   5 tech companies, deliberately cross-referencing each other (Apple
   partnering with OpenAI, NVIDIA depending on TSMC, etc.). This proved the
   *pipeline* worked, but wasn't real-world data.
2. **Tried real earnings-call transcripts** (`lamini/earnings-calls-qa`) for
   semiconductor companies (NVIDIA, AMD, Intel, Qualcomm, Broadcom). This
   *failed* — directly verified by inspecting the raw transcript text — real
   earnings calls are companies narrating their own quarter, and the sampled
   excerpts essentially never named competitors by name. Cross-document
   anchors came back at zero.
3. **Switched to financial news articles** (`ashraq/financial-news-articles`).
   News articles are written by journalists covering an industry, so they
   naturally discuss multiple companies in the same piece ("Amazon, Berkshire,
   JPMorgan create healthcare company..."). This is a structural property
   earnings calls don't have, and it's what makes real cross-document
   GraphRAG behavior demonstrable here.

The lesson: GraphRAG's value is entirely dependent on the data having genuine
cross-references. Single-entity-narrated content (one company's quarterly
call) is a poor fit; multi-entity-narrated content (news, comparative
analysis, industry reports) is a good fit. This is worth saying out loud in
an interview — it shows you understand the technique's actual precondition,
not just its mechanics.

## Key engineering decisions

- **Entity canonicalization** (`graph.py`): different extraction calls might
  label the same company `"nvidia"`, `"NVIDIA_Corp"`, or
  `"nvidia_corporation"`. Without normalizing these to one canonical ID before
  merging, the same real-world entity silently fragments into multiple
  disconnected graph nodes — and the cross-document linking GraphRAG depends
  on breaks invisibly. A small alias map collapses known variants.
- **Singleton community merging** (`graph.py`): Louvain clustering can leave
  weakly-connected nodes isolated in their own one-node "community." These add
  noise without insight, so after detection, singletons are merged into
  whichever neighbor they're most strongly connected to.
- **Graceful relationship-type handling** (`extractor.py`): cloud-hosted LLMs
  occasionally invent a relationship type outside the allowed schema (e.g.
  `REPORTS_ON` for journalism content that wasn't anticipated in a
  business-document schema). Rather than failing the entire document and
  burning retries on an error retrying won't fix, unrecognized types are
  remapped via a synonym table where possible, or dropped individually —
  the rest of the extraction still succeeds.
- **Retry with backoff on transient failures** (`extractor.py`): cloud API
  calls can time out (504) under load. These are now caught and retried with
  increasing backoff, separately from JSON-parsing retries, which need no
  delay since they're a model-output problem, not a network one.

## Known limitations (own these in an interview, don't hide them)

- **Scale**: `networkx` in-memory graphs and per-document LLM calls are fine
  for tens of documents; thousands would need a real graph database (Neo4j)
  and batched/async extraction. The natural next step, not yet built.
- **Cloud model non-determinism**: even at `temperature=0`, Ollama Cloud
  doesn't guarantee identical output between runs, since requests may route
  to different backend replicas. Local model hosting would be fully
  deterministic at the cost of needing real GPU/VRAM.
- **No persistence layer**: the graph index is cached to a local pickle file
  between runs, not a real database — fine for a demo, not for production.
- **Single license caveat**: the financial news dataset is wire-service
  content (Reuters/CNBC/WSJ via a Kaggle scrape), not openly licensed —
  appropriate for local learning/demo use, not for redistributing the raw text.

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Sign in to Ollama Cloud** (free, no credit card)
```bash
ollama signin
```
This opens a browser to create/log into a free account. No model download
needed — `gpt-oss:20b-cloud` runs on Ollama's infrastructure, not your machine.

**3. Run it**
```bash
python main.py --demo      # automated walkthrough, 4 preset questions
python main.py              # interactive mode — ask your own questions
python main.py --cache      # skip extraction, reuse the saved index
```

## Interactive commands

```
local  <question>    Answer via graph traversal (specific, relationship-shaped questions)
global <question>    Answer via community synthesis (broad, thematic questions)
graph                Show all extracted entities and relationships
stats                Show graph statistics
help                 Show command list
quit                 Exit
```

Example questions (matched to the current dataset — 6 financial news
articles about Amazon/Berkshire/JPMorgan, Apple/Google/Microsoft, HomePod
privacy, the Spectre/Meltdown chip vulnerability, Leshi/LeEco, and AmeriLife):

```
local  What is Amazon's relationship with Berkshire Hathaway and JPMorgan?
local  How does the Spectre and Meltdown vulnerability affect Google and Microsoft?
global What technology and business themes connect Amazon, Apple, Google, and Microsoft?
global What risks are most commonly cited across these news articles?
```

## File structure

```
graphrag/
├── data.py            6 real financial news articles (multi-company, cross-referencing)
├── extractor.py       LLM-powered entity/relationship extraction (Ollama Cloud)
├── graph.py           Graph builder + entity canonicalization + Louvain clustering + summarization
├── query.py           Local (traversal) and global (synthesis) query logic
├── main.py            Pipeline orchestrator + interactive CLI
├── requirements.txt   Python dependencies
└── README.md          This file
```

## Using your own documents

Edit `data.py` and replace the `TRANSCRIPTS` list with your own documents —
each needs an `id`, `title`, and `text` field. For GraphRAG to show its real
value, prioritize documents that **genuinely reference shared entities**
across each other (see "Why this dataset" above) — this is the actual
precondition for the technique to demonstrate anything beyond what plain RAG
already does.
