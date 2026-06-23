"""
FastAPI web backend for the GraphRAG Knowledge Engine.

Serves:
  - GET  /                        the web UI (static/index.html)
  - GET  /api/graph               full graph as JSON for vis-network
  - GET  /api/stats               graph statistics
  - GET  /api/communities         community summaries
  - POST /api/query               ask a local or global question
  - GET  /api/documents           list all documents
  - POST /api/documents           add a new document (triggers background re-index)
  - DELETE /api/documents/{id}    delete a document (triggers background re-index)
  - GET  /api/reindex-status      poll re-indexing progress
"""

import sys
import json
import uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Literal

sys.path.insert(0, str(Path(__file__).parent.parent))

from data import TRANSCRIPTS as BASE_TRANSCRIPTS
import data as data_module
import main as main_module          # imported as module so we can patch its namespace
from main import build_index
from query import local_query, global_query

app = FastAPI(title="GraphRAG Knowledge Engine API")

STATIC_DIR = Path(__file__).parent / "static"

# Extra documents added via the web UI are persisted here so they
# survive server restarts.
DOCS_FILE = Path(__file__).parent.parent / "documents_extra.json"

_index = None
_documents = list(BASE_TRANSCRIPTS)   # mutable; starts from data.py
_reindex_status = {"running": False, "message": ""}


# ── Document persistence helpers ──────────────────────────────────────────────

def _load_extra_docs():
    """Merge BASE_TRANSCRIPTS with anything previously saved via the web UI."""
    global _documents
    if DOCS_FILE.exists():
        try:
            with open(DOCS_FILE) as f:
                extra = json.load(f)
            base_ids = {d["id"] for d in BASE_TRANSCRIPTS}
            new_extra = [d for d in extra if d["id"] not in base_ids]
            _documents = list(BASE_TRANSCRIPTS) + new_extra
        except Exception:
            _documents = list(BASE_TRANSCRIPTS)
    else:
        _documents = list(BASE_TRANSCRIPTS)


def _save_extra_docs():
    """Persist only the user-added documents (not the base ones from data.py)."""
    base_ids = {d["id"] for d in BASE_TRANSCRIPTS}
    extra = [d for d in _documents if d["id"] not in base_ids]
    with open(DOCS_FILE, "w") as f:
        json.dump(extra, f, indent=2)


# ── Index helpers ─────────────────────────────────────────────────────────────

def _patch_transcripts():
    """
    Patch TRANSCRIPTS in every module that might hold a local copy.
    Needed because `from data import TRANSCRIPTS` in main.py creates
    a separate binding that data_module.TRANSCRIPTS alone won't reach.
    """
    data_module.TRANSCRIPTS = _documents
    main_module.TRANSCRIPTS = _documents   # fixes the 'documents: 6' bug


def get_index():
    global _index
    if _index is None:
        print("Loading GraphRAG index (using cache if available)...")
        _patch_transcripts()
        _index = build_index(use_cache=True)
        print(f"Index ready: {_index['stats']}")
    return _index


def _do_reindex():
    """Background task: rebuild index from scratch after document changes."""
    global _index, _reindex_status
    _reindex_status = {"running": True, "message": "Extracting entities and rebuilding graph…"}
    try:
        _patch_transcripts()
        _index = build_index(use_cache=False)
        _reindex_status = {
            "running": False,
            "message": f"Done — {_index['stats']}",
        }
        print(f"Re-index complete: {_index['stats']}")
    except Exception as e:
        _reindex_status = {"running": False, "message": f"Error during re-index: {e}"}
        print(f"Re-index failed: {e}")


# ── Request models ────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    mode: Literal["local", "global"]


class AddDocRequest(BaseModel):
    title: str
    text: str


# ── Startup ───────────────────────────────────────────────────────────────────

@app.on_event("startup")
def startup():
    _load_extra_docs()
    get_index()


# ── Existing API endpoints ────────────────────────────────────────────────────

@app.get("/api/stats")
def get_stats():
    index = get_index()
    return index["stats"]


@app.get("/api/graph")
def get_graph():
    index = get_index()
    G = index["graph"]
    community_map = index["community_map"]

    nodes = []
    for node_id, data in G.nodes(data=True):
        nodes.append({
            "id": node_id,
            "label": data.get("name", node_id),
            "group": community_map.get(node_id, 0),
            "title": f"{data.get('type', '?')}: {data.get('description', '')}",
        })

    edges = []
    for src, tgt, data in G.edges(data=True):
        rel_types = ", ".join(data.get("types", []))
        edges.append({
            "from": src,
            "to": tgt,
            "label": rel_types,
            "title": data.get("description", ""),
        })

    return {"nodes": nodes, "edges": edges}


@app.get("/api/communities")
def get_communities():
    index = get_index()
    return [
        {"id": cid, "summary": summary}
        for cid, summary in sorted(index["community_summaries"].items())
    ]


@app.post("/api/query")
def post_query(req: QueryRequest):
    index = get_index()
    G = index["graph"]

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        if req.mode == "local":
            transcripts = index.get("transcripts", [])
            result = local_query(req.question, G, transcripts)
        else:
            result = global_query(req.question, index["community_summaries"], G)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {e}")

    return result


# ── Document management endpoints ─────────────────────────────────────────────

@app.get("/api/documents")
def get_documents():
    """Return all documents (base + user-added)."""
    return _documents


@app.post("/api/documents")
def add_document(req: AddDocRequest, background_tasks: BackgroundTasks):
    """Add a new article and trigger a background re-index."""
    global _documents

    if not req.title.strip() or not req.text.strip():
        raise HTTPException(status_code=400, detail="Title and text are both required.")

    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    doc = {"id": doc_id, "title": req.title.strip(), "text": req.text.strip()}
    _documents.append(doc)
    _save_extra_docs()

    # Re-index in the background so the HTTP response returns immediately.
    background_tasks.add_task(_do_reindex)

    return {
        "id": doc_id,
        "status": "added",
        "message": "Article added. Re-indexing in background — poll /api/reindex-status for progress.",
    }


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str, background_tasks: BackgroundTasks):
    """Delete an article by ID and trigger a background re-index."""
    global _documents

    new_list = [d for d in _documents if d["id"] != doc_id]
    if len(new_list) == len(_documents):
        raise HTTPException(status_code=404, detail="Document not found.")

    _documents = new_list
    _save_extra_docs()
    background_tasks.add_task(_do_reindex)

    return {"status": "deleted", "id": doc_id}


@app.get("/api/reindex-status")
def reindex_status():
    """Poll this while re-indexing is running."""
    return _reindex_status


# ── Static frontend (must be last so /api/* routes take priority) ─────────────
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
