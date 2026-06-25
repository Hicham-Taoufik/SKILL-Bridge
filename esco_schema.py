"""
Latent Competency Synthesis — frozen JSON contract and validation (ESCO v1.2.1 SFT).
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

SYSTEM_PROMPT = (
    "You are a deterministic ESCO v1.2.1 semantic parser. "
    "Map the user text to standardized ESCO skills and occupations. "
    "Output valid JSON only with no markdown, no code fences, and no explanatory prose."
)

LanguageCode = Literal["fr", "ar", "en", "mixed"]
DocumentType = Literal["syllabus", "course_description", "cv"]
CompetencyType = Literal["hard_skill", "soft_skill", "knowledge"]


class CompetencyTypeEnum(str, Enum):
    hard_skill = "hard_skill"
    soft_skill = "soft_skill"
    knowledge = "knowledge"


class SkillItem(BaseModel):
    label: str = Field(min_length=1)
    esco_id: str = Field(pattern=r"^http://data\.europa\.eu/esco/(skill|occupation)/")
    confidence_score: float = Field(ge=0.0, le=1.0)
    source_span: str = Field(min_length=1)
    reasoning_trace: str = Field(min_length=1)
    competency_type: CompetencyType


class OccupationItem(BaseModel):
    label: str = Field(min_length=1)
    esco_id: str = Field(pattern=r"^http://data\.europa\.eu/esco/occupation/")
    confidence_score: float = Field(ge=0.0, le=1.0)
    source_span: str = Field(min_length=1)
    reasoning_trace: str = Field(min_length=1)


class LatentCompetencyOutput(BaseModel):
    language: LanguageCode
    document_type: DocumentType
    occupations: list[OccupationItem] = Field(default_factory=list)
    skills: list[SkillItem] = Field(default_factory=list)
    unmapped_spans: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    needs_review: bool = False

    @model_validator(mode="after")
    def skills_or_unmapped(self) -> "LatentCompetencyOutput":
        if not self.skills and not self.unmapped_spans and not self.needs_review:
            pass
        return self


def build_user_prompt(document_type: DocumentType, text: str) -> str:
    return f"document_type: {document_type}\ntext: {text}"


def output_to_json_str(output: LatentCompetencyOutput, *, indent: bool = False) -> str:
    return output.model_dump_json(indent=2 if indent else None, exclude_none=True)


def parse_assistant_json(content: str) -> LatentCompetencyOutput:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    data = json.loads(cleaned)
    return LatentCompetencyOutput.model_validate(data)


def validate_training_row(
    user_text: str,
    assistant_content: str,
    *,
    valid_esco_ids: set[str] | None = None,
    case_insensitive_span: bool = False,
) -> tuple[bool, list[str]]:
    """Validate one SFT row; returns (ok, error_messages)."""
    errors: list[str] = []

    if "```" in assistant_content:
        errors.append("assistant content contains markdown code fences")

    try:
        output = parse_assistant_json(assistant_content)
    except Exception as exc:
        return False, [f"JSON/schema error: {exc}"]

    haystack = user_text if not case_insensitive_span else user_text.lower()
    for skill in output.skills:
        if valid_esco_ids is not None and skill.esco_id not in valid_esco_ids:
            errors.append(f"unknown esco_id: {skill.esco_id}")
        needle = skill.source_span if not case_insensitive_span else skill.source_span.lower()
        if needle not in haystack:
            errors.append(f"source_span not in user text: {skill.source_span!r}")

    for occ in output.occupations:
        if valid_esco_ids is not None and occ.esco_id not in valid_esco_ids:
            errors.append(f"unknown esco_id: {occ.esco_id}")
        needle = occ.source_span if not case_insensitive_span else occ.source_span.lower()
        if needle not in haystack:
            errors.append(f"occupation source_span not in user text: {occ.source_span!r}")

    for span in output.unmapped_spans:
        needle = span if not case_insensitive_span else span.lower()
        if needle and needle not in haystack:
            errors.append(f"unmapped_span not in user text: {span!r}")

    return len(errors) == 0, errors


def validate_messages_row(
    row: dict[str, Any],
    *,
    valid_esco_ids: set[str] | None = None,
    case_insensitive_span: bool = False,
) -> tuple[bool, list[str]]:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        return False, ["missing or invalid messages array"]

    assistant = next((m for m in messages if m.get("role") == "assistant"), None)
    user = next((m for m in messages if m.get("role") == "user"), None)
    if not assistant or not user:
        return False, ["missing user or assistant message"]

    user_content = user.get("content", "")
    if "text:" in user_content:
        text_part = user_content.split("text:", 1)[1].strip()
    else:
        text_part = user_content

    return validate_training_row(
        text_part,
        assistant.get("content", ""),
        valid_esco_ids=valid_esco_ids,
        case_insensitive_span=case_insensitive_span,
    )
