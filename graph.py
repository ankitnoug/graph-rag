"""
Graph construction, Louvain community detection, and community summarization
using a local Ollama model.
"""

import re
import networkx as nx
import ollama
from collections import defaultdict
from networkx.algorithms.community import louvain_communities

from extractor import MODEL

# Canonical name mapping — different extractions may call the same real-world
# company by slightly different ids (e.g. "nvidia_corp" vs "nvidia" vs
# "nvidia_corporation"). Without normalization these become separate nodes
# and the cross-document linking that GraphRAG depends on silently breaks.
# This maps common suffix/variant patterns down to one canonical id per
# known company, so the same entity always merges into the same node
# regardless of which document/extraction call produced it.
CANONICAL_ALIASES = {
    "nvidia_corp": "nvidia", "nvidia_corporation": "nvidia", "nvidia_inc": "nvidia",
    "amd_inc": "amd", "advanced_micro_devices": "amd",
    "intel_corp": "intel", "intel_corporation": "intel",
    "qualcomm_inc": "qualcomm", "qualcomm_incorporated": "qualcomm",
    "broadcom_inc": "broadcom", "broadcom_corporation": "broadcom",
    "tsmc_corp": "tsmc", "taiwan_semiconductor": "tsmc",
    "apple_inc": "apple", "apple_corporation": "apple",
    "microsoft_corp": "microsoft", "microsoft_corporation": "microsoft",
    "google_llc": "google", "alphabet": "google", "alphabet_inc": "google",
    "amazon_inc": "amazon", "amazon_com": "amazon",
    "meta_platforms": "meta", "meta_inc": "meta",
    "samsung_electronics": "samsung",
    "micron_technology": "micron",
}


def _canonicalize(eid: str) -> str:
    """Normalize an entity id to its canonical form, stripping common
    corporate suffixes the model sometimes adds inconsistently."""
    eid = eid.lower().strip()
    eid = re.sub(r'_(corp|corporation|inc|incorporated|ltd|llc|company|co)$', '', eid)
    return CANONICAL_ALIASES.get(eid, eid)


# ─── BUILD GRAPH ─────────────────────────────────────────────────────────────

def build_graph(extractions: list) -> nx.Graph:
    print("[2/4] Building knowledge graph...")
    G = nx.Graph()
    entity_registry = {}

    for doc in extractions:
        doc_id, doc_title = doc["doc_id"], doc["doc_title"]

        for e in doc.get("entities", []):
            eid = _canonicalize(e["id"])
            if eid not in entity_registry:
                entity_registry[eid] = {
                    "name": e["name"],
                    "type": e["type"],
                    "description": e["description"],
                    "source_docs": [doc_id],
                    "source_titles": [doc_title],
                }
                G.add_node(eid, **entity_registry[eid])
            else:
                if doc_id not in entity_registry[eid]["source_docs"]:
                    entity_registry[eid]["source_docs"].append(doc_id)
                    entity_registry[eid]["source_titles"].append(doc_title)
                    G.nodes[eid]["source_docs"] = entity_registry[eid]["source_docs"]
                    G.nodes[eid]["source_titles"] = entity_registry[eid]["source_titles"]

        for r in doc.get("relationships", []):
            src = _canonicalize(r["source"])
            tgt = _canonicalize(r["target"])
            if src in entity_registry and tgt in entity_registry:
                if G.has_edge(src, tgt):
                    G[src][tgt]["weight"] += 1
                    if r["type"] not in G[src][tgt]["types"]:
                        G[src][tgt]["types"].append(r["type"])
                else:
                    G.add_edge(src, tgt, weight=1, types=[r["type"]], description=r.get("description", ""))

    cross_doc = [(n, d) for n, d in G.nodes(data=True) if len(d.get("source_docs", [])) > 1]
    print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    print(f"  Cross-document entities (multi-hop anchors): {len(cross_doc)}")
    for n, d in sorted(cross_doc, key=lambda x: -len(x[1].get("source_docs", []))):
        print(f"    - {d['name']}: {', '.join(d['source_titles'])}")
    print()
    return G


# ─── COMMUNITY DETECTION (Louvain, no LLM needed) ───────────────────────────

def detect_communities(G: nx.Graph) -> dict:
    print("[3/4] Detecting communities (Louvain)...")

    components = list(nx.connected_components(G))
    largest_cc = G.subgraph(max(components, key=len)).copy()
    communities = louvain_communities(largest_cc, weight="weight", seed=42)

    community_map = {}
    for cid, members in enumerate(communities):
        for node in members:
            community_map[node] = cid

    next_id = len(communities)
    for node in G.nodes():
        if node not in community_map:
            community_map[node] = next_id
            next_id += 1

    # Merge singleton communities into their nearest connected neighbor's
    # community. A node ends up isolated either because it has no edges at
    # all (rare extraction miss) or because Louvain split it off despite
    # having one weak edge — in both cases a 1-node "community" adds noise
    # without adding insight, so fold it into whatever it's actually
    # connected to.
    groups = defaultdict(list)
    for node, cid in community_map.items():
        groups[cid].append(node)

    merged_count = 0
    for cid, nodes in list(groups.items()):
        if len(nodes) != 1:
            continue
        lone_node = nodes[0]
        neighbors = list(G.neighbors(lone_node))
        if not neighbors:
            continue  # truly isolated, nothing to merge into — leave it
        best_neighbor = max(neighbors, key=lambda n: G[lone_node][n].get("weight", 1))
        target_cid = community_map[best_neighbor]
        community_map[lone_node] = target_cid
        merged_count += 1

    if merged_count:
        print(f"  Merged {merged_count} singleton node(s) into their nearest neighbor's community")

    groups = defaultdict(list)
    for node, cid in community_map.items():
        groups[cid].append(node)

    print(f"  Found {len(groups)} communities:")
    for cid, nodes in sorted(groups.items()):
        names = [G.nodes[n].get("name", n) for n in nodes[:6]]
        suffix = "..." if len(nodes) > 6 else ""
        print(f"    Community {cid} ({len(nodes)} nodes): {', '.join(names)}{suffix}")
    print()
    return community_map


# ─── COMMUNITY SUMMARIZATION (Ollama Cloud) ─────────────────────────────────

def summarize_communities(G: nx.Graph, community_map: dict, transcripts: list = None) -> dict:
    """Pre-summarize each community using Ollama Cloud. This is the
    core GraphRAG 'global query' trick: synthesis work happens once at index
    time, not at every query time."""
    print("[4/4] Summarizing communities (Ollama Cloud)...")

    groups = defaultdict(list)
    for node, cid in community_map.items():
        groups[cid].append(node)

    summaries = {}

    for cid, nodes in sorted(groups.items()):
        entity_lines = []
        for node in nodes:
            d = G.nodes.get(node, {})
            entity_lines.append(f"- {d.get('name', node)} ({d.get('type', '?')}): {d.get('description', '')}")

        edge_lines = []
        for src, tgt, data in G.edges(data=True):
            if community_map.get(src) == cid and community_map.get(tgt) == cid:
                sn = G.nodes[src].get("name", src)
                tn = G.nodes[tgt].get("name", tgt)
                edge_lines.append(f"- {sn} -> {tn} [{', '.join(data.get('types', []))}]")

        if len(nodes) < 2:
            d = G.nodes.get(nodes[0], {})
            summaries[cid] = f"Isolated entity: {d.get('name', nodes[0])} - {d.get('description', '')}"
            print(f"  Community {cid}: singleton, skipped LLM call")
            continue

        context = "Entities:\n" + "\n".join(entity_lines)
        if edge_lines:
            context += "\n\nRelationships:\n" + "\n".join(edge_lines)

        prompt = f"""Summarize this cluster from a financial knowledge graph in 3 sentences.
What connects these entities, and what strategic themes or risks emerge? Be specific.
Return ONLY the 3-sentence summary as plain text, no preamble, no markdown.

{context}

Summary:"""

        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.3},
        )
        summaries[cid] = response["message"]["content"].strip()
        print(f"  Community {cid} ({len(nodes)} nodes) summarized")

    print()
    return summaries
