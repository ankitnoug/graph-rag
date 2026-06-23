#!/usr/bin/env python3
"""
GraphRAG Knowledge Engine — powered by Gemini 2.5 Flash (free tier, no credit card)
======================================================================================
Uses Google's free Gemini API for entity/relationship extraction, community
summarization, and query answering. Louvain community detection (networkx)
runs locally with no API calls.

Setup:
  pip install -r requirements.txt
  cp .env.example .env       # then paste your free key into .env
  Get a free key: https://aistudio.google.com/app/apikey

Usage:
  python main.py              # run pipeline then interactive loop
  python main.py --cache      # load cached index (skip extraction, no API calls)
  python main.py --demo       # run pipeline + 4 preset demo queries
"""

import sys
import os
import pickle
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data import TRANSCRIPTS
from extractor import extract_all
from graph import build_graph, detect_communities, summarize_communities
from query import local_query, global_query

CACHE = Path(__file__).parent / ".index_cache.pkl"

BANNER = """
╔══════════════════════════════════════════════════════╗
║       GraphRAG Knowledge Engine                        ║
║       Powered by local Ollama (gpt-oss:20b-cloud, free)        ║
╚══════════════════════════════════════════════════════╝
"""

HELP = """
Commands:
  local  <question>    Answer via graph traversal (specific questions)
  global <question>    Answer via community synthesis (broad themes)
  graph                Show all entities and relationships
  stats                Show graph statistics
  help                 Show this help
  quit                 Exit

Example questions:
  local  What is Amazon's relationship with Berkshire Hathaway and JPMorgan?
  local  How does the Spectre and Meltdown vulnerability affect Google and Microsoft?
  local  What products does Apple's HomePod rely on?
  global What technology and business themes connect Amazon, Apple, Google, and Microsoft?
  global What risks are most commonly cited across these news articles?
  global How are these companies using ecosystem lock-in as a strategy?
"""


def build_index(use_cache: bool = False) -> dict:
    if use_cache and CACHE.exists():
        print("  Loading cached index...")
        with open(CACHE, "rb") as f:
            index = pickle.load(f)
        print(f"  Loaded: {index['stats']}\n")
        return index

    extractions = extract_all(TRANSCRIPTS)
    G = build_graph(extractions)
    community_map = detect_communities(G)
    community_summaries = summarize_communities(G, community_map, TRANSCRIPTS)

    index = {
        "graph": G,
        "community_map": community_map,
        "community_summaries": community_summaries,
        "transcripts": TRANSCRIPTS,
        "stats": {
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "communities": len(set(community_map.values())),
            "documents": len(TRANSCRIPTS),
        }
    }

    with open(CACHE, "wb") as f:
        pickle.dump(index, f)
    print(f"  Index cached to {CACHE}\n")
    return index


def show_graph(G):
    print(f"\n{'─'*56}")
    print(f"  KNOWLEDGE GRAPH  ({G.number_of_nodes()} entities, {G.number_of_edges()} edges)")
    print(f"{'─'*56}")

    from collections import defaultdict
    by_type = defaultdict(list)
    for node, data in G.nodes(data=True):
        by_type[data.get("type", "OTHER")].append((data.get("name", node), data.get("description", "")))

    for entity_type, entities in sorted(by_type.items()):
        print(f"\n  [{entity_type}]")
        for name, desc in entities:
            short_desc = desc[:72] + "..." if len(desc) > 72 else desc
            print(f"    · {name}: {short_desc}")

    print(f"\n  RELATIONSHIPS (up to 20):")
    for i, (src, tgt, data) in enumerate(G.edges(data=True)):
        if i >= 20:
            print("    ...")
            break
        sn = G.nodes[src].get("name", src)
        tn = G.nodes[tgt].get("name", tgt)
        rel = ", ".join(data.get("types", ["?"]))
        print(f"    {sn}  →[{rel}]→  {tn}")
    print()


def print_answer(result: dict):
    print(f"\n{'═'*56}")
    qtype = result["query_type"].upper()
    print(f"  {qtype} ANSWER")
    print(f"{'─'*56}")

    for line in result["answer"].split("\n"):
        if line.strip():
            wrapped = textwrap.fill(line, width=66, subsequent_indent="    ")
            print(f"  {wrapped}")
        else:
            print()

    print(f"{'─'*56}")
    if result["query_type"] == "local":
        print(f"  Anchors: {result['anchors']}")
        print(f"  Traversed: {result['nodes_traversed']} nodes, {result['edges_traversed']} edges")
    else:
        print(f"  Synthesized: {result['communities_synthesized']} communities")
        print(f"  Graph size: {result['total_graph_nodes']} total entities")
    print(f"{'═'*56}\n")


def run_demo(index):
    G = index["graph"]
    cs = index["community_summaries"]
    transcripts = index["transcripts"]

    demos = [
        ("local",  "What is Amazon's relationship with Berkshire Hathaway and JPMorgan?"),
        ("local",  "How does the Spectre and Meltdown chip vulnerability affect Google and Microsoft?"),
        ("global", "What technology and business themes connect Amazon, Apple, Google, and Microsoft?"),
        ("global", "What risks are most commonly cited across these news articles?"),
    ]

    for qtype, question in demos:
        print(f"\n{'>'*3} [{qtype.upper()}] {question}")
        if qtype == "local":
            result = local_query(question, G, transcripts)
        else:
            result = global_query(question, cs, G)
        print_answer(result)
        try:
            input("  [Enter for next query...] ")
        except EOFError:
            pass


def run_interactive(index):
    G = index["graph"]
    cs = index["community_summaries"]
    transcripts = index["transcripts"]

    show_graph(G)
    print(f"  Stats: {index['stats']}")
    print(HELP)

    while True:
        try:
            raw = input("graphrag> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not raw:
            continue

        parts = raw.split(" ", 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("quit", "exit", "q"):
            print("Goodbye.")
            break
        elif cmd == "help":
            print(HELP)
        elif cmd == "stats":
            print(f"\n  {index['stats']}\n")
        elif cmd == "graph":
            show_graph(G)
        elif cmd == "local":
            if not arg:
                print("  Usage: local <your question>")
                continue
            result = local_query(arg, G, transcripts)
            print_answer(result)
        elif cmd == "global":
            if not arg:
                print("  Usage: global <your question>")
                continue
            result = global_query(arg, cs, G)
            print_answer(result)
        else:
            print(f"  Unknown command '{cmd}'. Type 'help' for usage.")


if __name__ == "__main__":
    print(BANNER)

    if "--cache" not in sys.argv:
        try:
            import ollama
            from extractor import MODEL
            if "cloud" not in MODEL:
                installed = {m.model for m in ollama.list().models}
                if not any(MODEL in name for name in installed):
                    print(f"ERROR: Model '{MODEL}' not found in Ollama.\n")
                    print(f"Pull it first:\n  ollama pull {MODEL}\n")
                    sys.exit(1)
        except Exception as e:
            print("ERROR: Could not reach Ollama.\n")
            print("Make sure Ollama is installed and running:")
            print("  1. Install: https://ollama.com/download")
            print(f"  2. Pull the model: ollama pull qwen2.5:3b")
            print("  3. Ollama usually starts automatically; if not, run 'ollama serve'")
            print(f"\nDetails: {e}\n")
            sys.exit(1)

    use_cache = "--cache" in sys.argv
    demo_mode = "--demo" in sys.argv

    print("[STARTUP] Building index...")
    index = build_index(use_cache=use_cache)
    print("[STARTUP] Index ready.\n")

    if demo_mode:
        run_demo(index)
    else:
        run_interactive(index)
