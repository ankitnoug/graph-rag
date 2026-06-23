"""
Entity & Relationship Extractor — powered by Ollama Cloud.

Uses Ollama's cloud-hosted models (no local GPU/download needed — runs on
Ollama's own servers). Note: Ollama Cloud does NOT support the `format=`
JSON-schema-constrained decoding that local models support, so this prompts
the model to return JSON directly and parses/validates it manually with
Pydantic, retrying on parse failure.

Setup:
  1. ollama signin     (one-time, opens a browser to log in/create a free account)
  2. That's it — no `ollama pull` needed, the model runs on Ollama's infrastructure
"""

import json
import time
import ollama
from pydantic import BaseModel, ValidationError
from typing import Literal

MODEL = "gpt-oss:20b-cloud"
MAX_RETRIES = 4

# Known industry players to actively watch for. Real earnings-call transcripts
# mostly talk about the reporting company's own business — competitors and
# suppliers often get only a brief, generic mention ("our competitors," "the
# foundry") rather than being named outright. This seed list nudges the model
# to recognize and surface those mentions explicitly when they appear, which
# is what creates the cross-document links GraphRAG depends on. The model is
# NOT told to invent mentions that aren't there — only to notice ones that are.
KNOWN_INDUSTRY_ENTITIES = [
    "NVIDIA", "AMD", "Intel", "Qualcomm", "Broadcom", "TSMC", "Samsung",
    "Micron", "ASML", "Apple", "Microsoft", "Google", "Amazon", "Meta",
]


class Entity(BaseModel):
    id: str
    name: str
    type: Literal["COMPANY", "PERSON", "PRODUCT", "TECHNOLOGY", "RISK", "METRIC"]
    description: str


class Relationship(BaseModel):
    source: str
    target: str
    type: Literal[
        "PARTNERS_WITH", "COMPETES_WITH", "LEADS", "WORKS_AT",
        "SUPPLIES", "INVESTS_IN", "THREATENS", "PRODUCES", "DEPENDS_ON"
    ]
    description: str


class ExtractionResult(BaseModel):
    entities: list[Entity]
    relationships: list[Relationship]


PROMPT_TEMPLATE = """You are a knowledge graph extractor building a graph that will be used to
answer questions ACROSS multiple documents. The single most valuable thing you can extract is
a mention of any entity that also appears in OTHER documents — these cross-document links are
what make the graph useful, far more valuable than any internal detail of this one company.

Read the document below and extract entities and relationships between them.

CRITICAL — actively hunt for these, even when the mention is brief, indirect, or implied:
- Any competitor mentioned or clearly implied (e.g. "our GPU competitors" when discussing a
  company known to make GPUs should be resolved to the actual competitor name if industry
  context makes it obvious, such as AMD or NVIDIA)
- Any supplier, foundry, or manufacturing partner named (e.g. TSMC, Samsung, GlobalFoundries)
- Any customer or business partner named, even in passing
- Analysts asking questions often name competitors directly — these mentions count too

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
    {{"source": "entity_id", "target": "entity_id", "type": "PARTNERS_WITH|COMPETES_WITH|LEADS|WORKS_AT|SUPPLIES|INVESTS_IN|THREATENS|PRODUCES|DEPENDS_ON", "description": "one sentence"}}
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
  (COMPETES_WITH, SUPPLIES, PARTNERS_WITH, DEPENDS_ON, or THREATENS) connecting it to
  the main company in this document
- Do not leave any entity with zero relationships
- Return ONLY the JSON object, nothing else

Document title: {title}

Text:
{text}"""


def _extract_json(raw: str) -> str:
    """Strip markdown fences and grab the outermost {...} block, since cloud
    models without schema enforcement sometimes wrap output in commentary."""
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


def extract(doc: dict) -> dict:
    print(f"  Extracting: {doc['title']}")
    prompt = PROMPT_TEMPLATE.format(
        title=doc["title"],
        text=doc["text"],
        known_entities=", ".join(KNOWN_INDUSTRY_ENTITIES),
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
            parsed = ExtractionResult.model_validate(data)
            result = {
                "doc_id": doc["id"],
                "doc_title": doc["title"],
                "entities": [e.model_dump() for e in parsed.entities],
                "relationships": [r.model_dump() for r in parsed.relationships],
            }
            print(f"    -> {len(result['entities'])} entities, {len(result['relationships'])} relationships")
            return result

        except (json.JSONDecodeError, ValidationError) as e:
            last_error = e
            print(f"    (attempt {attempt} produced invalid JSON, retrying...)")

        except Exception as e:
            # Catches network errors, timeouts (504), rate limits, and any
            # other transient failure from the cloud call itself — these are
            # not the model's fault and almost always succeed on retry.
            last_error = e
            wait = attempt * 5  # small backoff: 5s, 10s, 15s — gives an
                                 # overloaded model a moment to recover
            print(f"    (attempt {attempt} failed: {e}; waiting {wait}s before retry...)")
            time.sleep(wait)

    raise RuntimeError(f"Extraction failed for {doc['title']} after {MAX_RETRIES} attempts: {last_error}")


def extract_all(transcripts: list) -> list:
    print(f"\n[1/4] Extracting entities from {len(transcripts)} documents (Ollama Cloud, {MODEL})...")
    results = [extract(doc) for doc in transcripts]
    print(f"  Done.\n")
    return results
