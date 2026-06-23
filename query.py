"""
Query engine — local (graph traversal) and global (community synthesis),
both using Ollama Cloud to generate the final natural-language answer.
"""

import re
import ollama
import networkx as nx

from extractor import MODEL


def _clean_answer(text: str) -> str:
    """Strip stray citation-marker artifacts some models echo back, like
    【GRAPH CONTEXT】or 【Graph Context】, which leak from the prompt structure
    into the answer and add no value to the reader."""
    text = re.sub(r'【[^】]*】', '', text)
    text = re.sub(r'\s{2,}', ' ', text)  # collapse any double-spaces left behind
    return text.strip()


def _call_ollama(system: str, prompt: str) -> str:
    full_prompt = f"{system}\n\n{prompt}"
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": full_prompt}],
        options={"temperature": 0.3},
    )
    raw = response["message"]["content"].strip()
    return _clean_answer(raw)


def _find_anchors(query: str, G: nx.Graph, top_k: int = 3) -> list:
    """Keyword-based anchor finding — matches query words against node names/descriptions."""
    q_words = set(re.sub(r'[^\w\s]', '', query.lower()).split())
    scores = []
    for node, data in G.nodes(data=True):
        name_words = set(data.get("name", "").lower().split())
        text = (data.get("name", "") + " " + data.get("description", "") + " " + data.get("type", "")).lower()
        score = len(q_words & set(text.split())) + len(q_words & name_words) * 2
        scores.append((node, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    result = [n for n, s in scores[:top_k] if s > 0]
    return result or [n for n, _ in scores[:top_k]]


def _traverse(G: nx.Graph, anchors: list, hops: int = 2):
    """Multi-hop BFS from anchor nodes."""
    visited = set()
    for anchor in anchors:
        if anchor in G:
            for node in nx.single_source_shortest_path_length(G, anchor, cutoff=hops):
                visited.add(node)
    edges = [(s, t, d) for s, t, d in G.edges(data=True) if s in visited and t in visited]
    return visited, edges


def local_query(query: str, G: nx.Graph, transcripts: list = None) -> dict:
    """Answer a specific question by traversing the graph from anchor nodes,
    then asking the model to synthesize an answer from that subgraph."""
    anchors = _find_anchors(query, G, top_k=3)
    anchor_names = [G.nodes[a].get("name", a) for a in anchors if a in G]
    nodes, edges = _traverse(G, anchors, hops=2)

    direct_neighbors = set(anchors)
    for a in anchors:
        if a in G:
            direct_neighbors.update(G.neighbors(a))

    def _node_priority(n):
        return (n not in anchors, n not in direct_neighbors)

    node_ctx = []
    for n in sorted(nodes, key=_node_priority)[:20]:
        d = G.nodes[n]
        sources = ", ".join(d.get("source_titles", []))
        node_ctx.append(f"- {d.get('name', n)} ({d.get('type','?')}): {d.get('description','')} [Source: {sources}]")

    seen = set()
    edge_ctx = []
    for src, tgt, data in sorted(edges, key=lambda e: (e[0] not in anchors and e[1] not in anchors)):
        key = tuple(sorted([src, tgt]))
        if key in seen:
            continue
        seen.add(key)
        sn = G.nodes[src].get("name", src) if src in G else src
        tn = G.nodes[tgt].get("name", tgt) if tgt in G else tgt
        edge_ctx.append(f"- {sn} -> {tn} [{', '.join(data.get('types', []))}]: {data.get('description', '')}")

    context = f"GRAPH CONTEXT (retrieved via {len(anchor_names)}-anchor, 2-hop traversal):\n\n"
    context += "Entities:\n" + "\n".join(node_ctx[:20])
    if edge_ctx:
        context += "\n\nRelationships:\n" + "\n".join(edge_ctx[:20])

    answer = _call_ollama(
        "You are a financial analyst. Answer questions using only the provided knowledge graph context. "
        "Be specific, cite companies and relationships directly in plain prose. Do not use any special "
        "citation markers or brackets — write naturally as if explaining to a colleague.",
        f"{context}\n\nQuestion: {query}\n\nAnswer:"
    )

    return {
        "answer": answer,
        "query_type": "local",
        "anchors": anchor_names,
        "nodes_traversed": len(nodes),
        "edges_traversed": len(edge_ctx),
    }


def global_query(query: str, community_summaries: dict, G: nx.Graph) -> dict:
    """Answer a broad question by synthesizing across all pre-built community
    summaries — no graph traversal, no per-document retrieval."""
    comm_ctx = "\n\n".join(
        f"COMMUNITY {cid}:\n{summary}"
        for cid, summary in sorted(community_summaries.items())
    )

    answer = _call_ollama(
        "You are a senior financial analyst. Answer broad thematic questions by synthesizing "
        "across ALL provided knowledge graph community summaries. Identify cross-cutting patterns, "
        "contradictions, and macro trends — not just what one community says. Write in plain prose "
        "without special citation markers or brackets.",
        f"Community summaries:\n\n{comm_ctx}\n\nGlobal question: {query}\n\nSynthesized answer:"
    )

    return {
        "answer": answer,
        "query_type": "global",
        "communities_synthesized": len(community_summaries),
        "total_graph_nodes": G.number_of_nodes(),
    }
