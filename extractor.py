"""
Entity & Relationship Extractor — powered by Ollama Cloud.

Optimizations over the original:
  1. Per-document cache (.extraction_cache.json) — adding/deleting one article
     only calls the LLM for that article, not for all of them.
  2. Parallel extraction — remaining uncached docs are extracted concurrently
     (up to MAX_WORKERS at once) instead of one by one.

Setup:
  1. ollama signin     (one-time, opens a browser to log in/create a free account)
  2. That's it — no `ollama pull` needed, the model runs on Ollama's infrastructure
"""

import json
import time
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import ollama
from pydantic import BaseModel, ValidationError
from typing import Literal

MODEL = "gpt-oss:20b-cloud"
MAX_RETRIES = 4
MAX_WORKERS = 3          # concurrent LLM calls — keep low to avoid rate limits
CACHE_FILE = Path(__file__).parent / ".extraction_cache.json"

# Known industry players to actively watch for.
KNOWN_INDUSTRY_ENTITIES = [
    "NVIDIA", "AMD", "Intel", "Qualcomm", "Broadcom", "TSMC", "Samsung",
    "Micron", "ASML", "Apple", "Microsoft", "Google", "Amazon", "Meta",
    "OpenAI", "Anthropic", "DeepMind",
]

RELATIONSHIP_TYPES = [
    "PARTNERS_WITH", "COMPETES_WITH", "LEADS", "WORKS_AT",
    "SUPPLIES", "INVESTS_IN", "THREATENS", "PRODUCES", "DEPENDS_ON",
    "REPORTS_ON", "MENTIONS", "ACQUIRED", "OWNS",
]


# ── Pydantic models ────────────────────────────────────────────────────────────

class Entity(BaseModel):
    id: str
    name: str
    type: Literal["COMPANY", "PERSON", "PRODUCT", "TECHNOLOGY", "RISK", "METRIC"]
    description: str


class Relationship(BaseModel):
    source: str
    target: str
    type: str   # validated loosely — see _sanitize_relationships
    description: str


class ExtractionResult(BaseModel):
    entities: list[Entity]
    relationships: list[Relationship]


# ── Prompt ─────────────────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """You are a knowledge graph extractor building a graph that will be used to
answer questions ACROSS multiple documents. The single most valuable thing you can extract is
a mention of any entity that also appears in OTHER documents — these cross-document links are
what make the graph useful, far more valuable than any internal detail of this one document.

Read the document below and extract entities and relationships between them.

CRITICAL — actively hunt for these, even when the mention is brief, indirect, or implied:
- Any competitor, partner, or related company mentioned or clearly implied
- Any supplier, manufacturer, or business partner named
- Any customer or business relationship named, even in passing
- If this is a news article, the journalist/publication reporting on a company counts too

Pay special attention to whether any of these well-known industry players are mentioned,
named, or clearly referenced anywhere in the text (do not invent a mention if it is not
actually there, but do not miss one that is):
{known_entities}

Return ONLY a raw JSON object — no markdown formatting, no code fences, no tables,
no explanation before or after. Just the JSON object, starting with {{ and ending with }}.

Schema:
{{
  "entities": [
    {{"id": "snake_case_id", "name": "Display Name", "type": "COMPANY|PERSON|PRODUCT|TECHNOLOGY|RISK|METRIC", "description": "one sentence"}}
  ],
  "relationships": [
    {{"source": "entity_id", "target": "entity_id", "type": "one of: {relationship_types}", "description": "one sentence"}}
  ]
}}

Rules:
- Extract 8-12 entities and 10-15 relationships
- CRITICAL: every PERSON entity must have a relationship connecting them to the
  COMPANY entity they work for (type LEADS or WORKS_AT)
- CRITICAL: every PRODUCT or TECHNOLOGY entity must have a relationship connecting
  it to the COMPANY entity that owns/produces it (type PRODUCES)
- CRITICAL: if any competitor, supplier, or partner company is named anywhere in the
  text — even once, even briefly — it MUST appear as its own entity with a relationship
  connecting it to the main company in this document
- The relationship "type" field MUST be exactly one of the listed types — do not invent
  new types
- Do not leave any entity with zero relationships
- Return ONLY the JSON object, nothing else

Document title: {title}

Text:
{text}"""


# ── Per-document cache ─────────────────────────────────────────────────────────

def _doc_hash(doc: dict) -> str:
    """Stable hash of a document's content — used as cache key."""
    payload = f"{doc['id']}|{doc['title']}|{doc['text']}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text())
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_FILE.write_text(json.dumps(cache, indent=2))


# ── JSON / relationship helpers ────────────────────────────────────────────────

def _extract_json(raw: str) -> str:
    """Strip markdown fences and grab the outermost {...} block."""
    raw = raw.strip()
    if "```" in raw:
        parts = raw.split("```")
        raw = parts[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start:end + 1]
    return raw.strip()


def _sanitize_relationships(data: dict) -> dict:
    """
    Drop individual relationships with an invalid type instead of failing
    the entire document. Remaps common synonyms first.
    """
    synonym_map = {
        "WORKS_FOR": "WORKS_AT", "EMPLOYED_BY": "WORKS_AT",
        "RIVALS": "COMPETES_WITH", "COMPETITOR_OF": "COMPETES_WITH",
        "PROVIDES": "SUPPLIES", "MAKES": "PRODUCES", "MANUFACTURES": "PRODUCES",
        "COVERS": "REPORTS_ON", "WRITES_ABOUT": "REPORTS_ON",
    }
    cleaned = []
    dropped = 0
    for rel in data.get("relationships", []):
        rtype = rel.get("type", "").upper().strip()
        rtype = synonym_map.get(rtype, rtype)
        if rtype in RELATIONSHIP_TYPES:
            rel["type"] = rtype
            cleaned.append(rel)
        else:
            dropped += 1
    data["relationships"] = cleaned
    if dropped:
        print(f"    (dropped {dropped} relationship(s) with unrecognized type)")
    return data


# ── Single-document extraction ─────────────────────────────────────────────────

def _extract_one(doc: dict, cache: dict) -> dict:
    """
    Extract entities/relationships for one document.
    Returns from cache instantly if the document hasn't changed.
    """
    key = _doc_hash(doc)

    if key in cache:
        print(f"  [cache] {doc['title']}")
        return cache[key]

    print(f"  [LLM]   {doc['title']}")
    prompt = PROMPT_TEMPLATE.format(
        title=doc["title"],
        text=doc["text"],
        known_entities=", ".join(KNOWN_INDUSTRY_ENTITIES),
        relationship_types=", ".join(RELATIONSHIP_TYPES),
    )

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = ollama.chat(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0},
            )
            raw_content = response["message"]["content"]
            cleaned = _extract_json(raw_content)

            data = json.loads(cleaned)
            data = _sanitize_relationships(data)
            parsed = ExtractionResult.model_validate(data)

            result = {
                "doc_id": doc["id"],
                "doc_title": doc["title"],
                "entities": [e.model_dump() for e in parsed.entities],
                "relationships": [r.model_dump() for r in parsed.relationships],
            }
            print(f"    -> {len(result['entities'])} entities, {len(result['relationships'])} relationships")

            # Store in cache under this doc's hash
            cache[key] = result
            return result

        except (json.JSONDecodeError, ValidationError) as e:
            # Model output problem — retry immediately, no wait needed
            last_error = e
            print(f"    (attempt {attempt} produced invalid JSON, retrying...)")

        except Exception as e:
            # Network / API problem — back off before retrying
            last_error = e
            wait = attempt * 5
            print(f"    (attempt {attempt} failed: {e}; waiting {wait}s...)")
            time.sleep(wait)

    raise RuntimeError(
        f"Extraction failed for '{doc['title']}' after {MAX_RETRIES} attempts: {last_error}"
    )


# ── Public API ─────────────────────────────────────────────────────────────────

def extract_all(transcripts: list) -> list:
    """
    Extract entities from all documents.

    - Documents already in the cache are returned instantly (no API call).
    - New or changed documents are extracted in parallel (up to MAX_WORKERS).
    - Cache is saved after all extractions complete.
    """
    cache = _load_cache()

    cached_count  = sum(1 for doc in transcripts if _doc_hash(doc) in cache)
    pending_count = len(transcripts) - cached_count

    print(f"\n[1/4] Extracting entities from {len(transcripts)} documents "
          f"({cached_count} cached, {pending_count} need LLM)...")

    results_by_id = {}

    if pending_count == 0:
        # Everything is cached — no threads needed
        for doc in transcripts:
            result = _extract_one(doc, cache)
            results_by_id[doc["id"]] = result
    else:
        # Mix of cached + pending: run in a thread pool
        # Cached docs return instantly, so threads won't block each other
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {
                pool.submit(_extract_one, doc, cache): doc
                for doc in transcripts
            }
            for future in as_completed(futures):
                doc = futures[future]
                try:
                    result = future.result()
                    results_by_id[doc["id"]] = result
                except Exception as e:
                    print(f"  ERROR extracting '{doc['title']}': {e}")

    # Persist updated cache to disk
    _save_cache(cache)

    # Return in original document order
    ordered = [results_by_id[doc["id"]] for doc in transcripts if doc["id"] in results_by_id]

    print(f"  Done — {len(ordered)}/{len(transcripts)} documents extracted successfully.\n")
    return ordered
