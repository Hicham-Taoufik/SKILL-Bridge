"""
Use Case B — Title / degree / module → required skills (labels only, no URIs).
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

SYSTEM_PROMPT_UCB = (
    "You are an ESCO v1.2.1 labor-market skill advisor. "
    "Given a job title, hiring profile, degree track, or academic module, "
    "return required skills as human-readable labels only. "
    "Never output URIs, UUIDs, esco_id, conceptUri, or http links. "
    "Output valid JSON only with no markdown and no explanatory prose."
)

LanguageCode = Literal["fr", "ar", "en", "mixed"]
InputType = Literal["target_occupation", "job_title", "degree", "module"]


class SkillCategories(BaseModel):
    digital: list[str] = Field(default_factory=list)
    transversal: list[str] = Field(default_factory=list)
    green: list[str] = Field(default_factory=list)


class MetricsBlock(BaseModel):
    essential_count: int = Field(ge=0)
    optional_count: int = Field(ge=0)


class ProfileOutputUCB(BaseModel):
    language: LanguageCode
    input_type: InputType
    resolved_title: str = Field(min_length=1)
    essential_skills: list[str] = Field(default_factory=list)
    optional_skills: list[str] = Field(default_factory=list)
    skill_categories: SkillCategories = Field(default_factory=SkillCategories)
    related_occupations: list[str] = Field(default_factory=list)
    metrics: MetricsBlock
    needs_review: bool = False


def build_user_prompt_ucb(input_type: InputType, language: LanguageCode, text: str) -> str:
    return f"input_type: {input_type}\nlanguage: {language}\ntext: {text}"


def output_to_json_str_ucb(output: ProfileOutputUCB) -> str:
    return output.model_dump_json(exclude_none=True)


def parse_assistant_json_ucb(content: str) -> ProfileOutputUCB:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    data = json.loads(cleaned)
    return ProfileOutputUCB.model_validate(data)


def _contains_uri(text: str) -> bool:
    return bool(re.search(r"https?://|conceptUri|esco_id|/occupation/|/skill/", text, re.I))


def validate_ucb_row(user_content: str, assistant_content: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if "```" in assistant_content:
        errors.append("assistant contains markdown fences")
    if _contains_uri(assistant_content):
        errors.append("assistant contains URI or esco_id fields")

    try:
        out = parse_assistant_json_ucb(assistant_content)
    except Exception as exc:
        return False, [f"schema error: {exc}"]

    if out.metrics.essential_count != len(out.essential_skills):
        errors.append("essential_count mismatch")
    if out.metrics.optional_count != len(out.optional_skills):
        errors.append("optional_count mismatch")

    if out.needs_review and (out.essential_skills or out.optional_skills):
        errors.append("needs_review true but skills non-empty")

    if not out.needs_review and not out.essential_skills and out.input_type != "module":
        errors.append("empty essential_skills without needs_review")

    for label in out.essential_skills + out.optional_skills + out.related_occupations:
        if _contains_uri(label):
            errors.append(f"URI in label: {label[:40]}")

    return len(errors) == 0, errors


def validate_ucb_messages_row(row: dict[str, Any]) -> tuple[bool, list[str]]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return False, ["invalid messages"]
    assistant = next((m for m in messages if m.get("role") == "assistant"), None)
    user = next((m for m in messages if m.get("role") == "user"), None)
    if not assistant or not user:
        return False, ["missing user or assistant"]
    return validate_ucb_row(user.get("content", ""), assistant.get("content", ""))
