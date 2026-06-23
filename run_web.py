#!/usr/bin/env python3
"""
Launches the GraphRAG web UI.

Usage:
    python run_web.py

Then open http://localhost:8000 in your browser.

First launch will run the full extraction pipeline if no cached index
exists yet (same as `python main.py` without --cache) — watch the
terminal for progress. Subsequent launches reuse the cached graph
instantly.
"""
import uvicorn

if __name__ == "__main__":
    print("Starting GraphRAG web server at http://localhost:8000 ...")
    print("(First launch may take a minute if the graph isn't cached yet — watch for extraction progress below)\n")
    uvicorn.run("webapp.server:app", host="0.0.0.0", port=8000, reload=False)
