"""Validate complete submissions locally, independent of the provider's schema support."""
from __future__ import annotations

import json
from typing import Literal, Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def json_object(raw: str) -> dict:
    def unique_keys(pairs):
        result = dict(pairs)
        if len(pairs) != len(result):
            raise ValueError("Duplicate JSON field")
        return result

    def reject_constant(_):
        raise ValueError("Non-finite JSON number")

    obj = json.loads(raw, object_pairs_hook=unique_keys, parse_constant=reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


class StrictRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)


class Pick(StrictRecord):
    identifier: Text
    rationale: Text


class Guess(StrictRecord):
    rank: int = Field(ge=1, le=5)
    name: Text
    formula: str
    smiles: str
    inchikey14: str


class Answer(StrictRecord):
    schymanski_level: Literal["Level 2b", "Level 3", "Level 4", "Level 5"]
    predicted_formula: str
    reasoning: Text

    @model_validator(mode="after")
    def check_level(self):
        structures = self.schymanski_level in ("Level 2b", "Level 3")
        if structures != bool(self.top5_candidates):
            raise ValueError("Level 2b/3 requires candidates and Level 4/5 requires none")
        if bool(self.predicted_formula) != (self.schymanski_level != "Level 5"):
            raise ValueError("Provide a neutral formula except for Level 5")
        return self


class AgentAnswer(Answer):
    top5_candidates: list[Pick] = Field(max_length=5)
    evidence_chain: list[Text] = Field(min_length=1)
    diagnostic_peak_ids: list[Text] = Field(default_factory=list, max_length=8)


class C1Answer(Answer):
    top5_candidates: list[Guess] = Field(max_length=5)

    @model_validator(mode="after")
    def check_ranks(self):
        if any(c.rank != i for i, c in enumerate(self.top5_candidates, 1)):
            raise ValueError("C1 ranks must be unique, consecutive and in list order")
        return self


def audit_candidates(submission: dict, catalog: dict) -> dict:
    """Check even extraneous identity fields before schema validation, so conflicts are logged."""
    seen = set()
    invalid, normalized, duplicates = [], [], []
    items = submission.get("top5_candidates")
    for rank, item in enumerate(items if isinstance(items, list) else [], 1):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("identifier", "")).strip()
        row = catalog.get(cid)
        if not row or any(k in item and item[k] != row.get(k) for k in ("inchikey14", "name", "formula", "smiles")):
            invalid.append({"rank": rank, "identifier": cid, "reason": "unknown_or_conflicting_identity"})
            continue
        if row["inchikey14"] in seen:
            duplicates.append({"rank": rank, "identifier": cid})
            continue
        seen.add(row["inchikey14"])
        normalized.append({
            **row, "rank": rank, "rationale": item.get("rationale"), "grounded_in_tools": True,
        })
    return {"has_hallucination": bool(invalid), "hallucinated_items": invalid,
            "hallucinated_count": len(invalid), "duplicates": duplicates, "normalized_top5": normalized}
