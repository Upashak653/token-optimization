"""
output_controller/schema_enforcer.py

Binds a Pydantic model directly into Gemini's response_schema config so
the model's decoding is structurally constrained — not "ask nicely for
JSON in the prompt", but a hard decode-time constraint. Paired with
response_mime_type="application/json", this eliminates conversational
chatter ("Sure! Here's that information...") entirely, since there's no
valid JSON continuation that includes prose wrapper text.

This module builds the config kwargs that core.client.GeminiClient.generate()
already accepts (response_schema=...) — it doesn't duplicate SDK calls,
it prepares the schema + system instruction pairing correctly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


CHATTER_SUPPRESSION_INSTRUCTION = (
    "Respond with ONLY the JSON object matching the required schema. "
    "Do not include any explanation, preamble, acknowledgment, or "
    "conversational text before or after the JSON."
)


@dataclass
class SchemaEnforcedRequest:
    """
    Bundles everything needed for a schema-constrained generate() call.
    Pass response_schema and combined system_instruction straight through
    to GeminiClient.generate().
    """

    response_schema: type[BaseModel]
    system_instruction: str


def build_schema_enforced_request(
    schema: type[BaseModel],
    *,
    base_system_instruction: str | None = None,
) -> SchemaEnforcedRequest:
    """
    Combines a caller's own system instruction (persona, task context)
    with the chatter-suppression instruction. Both matter: the schema
    alone constrains the JSON *shape*, but models can still wrap it in
    prose without response_mime_type="application/json" being paired with
    an explicit no-chatter instruction — belt and suspenders.
    """
    parts = [base_system_instruction] if base_system_instruction else []
    parts.append(CHATTER_SUPPRESSION_INSTRUCTION)
    combined = "\n\n".join(parts)
    return SchemaEnforcedRequest(response_schema=schema, system_instruction=combined)


def parse_structured_response(raw_json_text: str, schema: type[BaseModel]) -> BaseModel:
    """
    Validates the model's raw JSON output against the schema. Even with
    response_schema enforced server-side, ALWAYS validate client-side too
    — enforcement reduces but doesn't guarantee malformed output can never
    happen (e.g. truncation at max_output_tokens mid-object). Fail loud
    here rather than passing an unvalidated dict deeper into the app.
    """
    return schema.model_validate_json(raw_json_text)


def strip_residual_chatter(text: str) -> str:
    """
    Defensive fallback for the rare case chatter leaks through anyway
    (e.g. a model version that doesn't fully respect response_mime_type).
    Extracts the first balanced {...} or [...] block from text. This is
    a safety net, not the primary mechanism — the primary mechanism is
    response_schema + response_mime_type at the API level.
    """
    text = text.strip()
    for open_char, close_char in (("{", "}"), ("[", "]")):
        start = text.find(open_char)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(text)):
            if text[i] == open_char:
                depth += 1
            elif text[i] == close_char:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return text