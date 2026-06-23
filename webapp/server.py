"""
FastAPI web backend for the GraphRAG Knowledge Engine.

Serves:
  - GET  /                  the web UI (static/index.html)
  - GET  /api/graph          full graph as JSON (nodes + edges) for vis-network
  - GET  /api/stats          graph statistics
  - GET  /api/communities    community summaries
  - POST /api/query          ask a local or global question

Reuses the existing pipeline (main.py's build_index) rather than
duplicating extraction/graph-building logic — the web layer is purely
a thin wrapper around the same engine the CLI uses.
"""

import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Literal

sys.path.insert(0, str(Path(__file__).parent.parent))

from main import build_index
from query import local_query, global_query

app = FastAPI(title="GraphRAG Knowledge Engine API")

STATIC_DIR = Path(__file__).parent / "static"

# Loaded once at startup, reused across requests — same pattern as the CLI's
# --cache flag, just held in memory for the life of the server process.
_index = None


def get_index():
    global _index
    if _index is None:
        print("Loading GraphRAG index (using cache if available)...")
        _index = build_index(use_cache=True)
        print(f"Index ready: {_index['stats']}")
    return _index


class QueryRequest(BaseModel):
    question: str
    mode: Literal["local", "global"]


@app.on_event("startup")
def startup():
    get_index()


@app.get("/api/stats")
def get_stats():
    index = get_index()
    return index["stats"]


@app.get("/api/graph")
def get_graph():
    """
    Returns the graph in vis-network's expected format:
    {"nodes": [{id, label, group, title}], "edges": [{from, to, label}]}
    """
    index = get_index()
    G = index["graph"]
    community_map = index["community_map"]

    nodes = []
    for node_id, data in G.nodes(data=True):
        nodes.append({
            "id": node_id,
            "label": data.get("name", node_id),
            "group": community_map.get(node_id, 0),
            "title": f"{data.get('type', '?')}: {data.get('description', '')}",  # hover tooltip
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


# Serve the frontend last, so /api/* routes above take priority
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
