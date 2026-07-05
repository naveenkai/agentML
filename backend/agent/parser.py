"""Parse structured XML-style tags out of LLM responses.

Agents are prompted to wrap structured output in pseudo-XML tags. This
module pulls those tags out so the rest of the system can act on them.

Recognized tags:
    <thinking>...</thinking>            → reasoning (rendered collapsed)
    <decision importance="...">...</>   → key decisions (rendered as cards)
    <stage>name</stage>                 → routing directive for orchestrator
    <problem_statement>...</>           → set by general agent before pipeline
    <stage_findings>...</>              → structured findings per stage
    <analysis_type>...</>               → descriptive | diagnostic | …
    <verdict>PROCEED|INTERVENE</>       → hungry agent verdict (parsed only)

Everything outside any tag is returned as `{"type":"text", "content":...}`.

Used by:
  - graph._make_agent_node  → render_events → parsed parts
  - graph._extract_stage_evidence  → decisions collected for hungry review
  - ws._handleWSEvent (frontend) → matches `type` to the right component
"""

import re
from typing import Optional


def parse_agent_text(text: str) -> list[dict]:
    """Parse agent text output into structured events.

    Looks for:
      <thinking>...</thinking>
      <decision importance="...">...</decision>
      <stage>...</stage>
      Plain text (everything else)

    Returns list of dicts with type and content.
    """
    if not text or not text.strip():
        return []

    parts = []
    remaining = text

    # Pattern for all structured tags
    pattern = re.compile(
        r'<thinking>(.*?)</thinking>'
        r'|<decision\s+importance=["\'](\w+)["\']>(.*?)</decision>'
        r'|<stage>(.*?)</stage>'
        r'|<problem_statement>(.*?)</problem_statement>'
        r'|<stage_findings>(.*?)</stage_findings>'
        r'|<analysis_type>(.*?)</analysis_type>',
        re.DOTALL,
    )

    last_end = 0
    for match in pattern.finditer(remaining):
        # Capture plain text before this match
        plain = remaining[last_end:match.start()].strip()
        if plain:
            parts.append({"type": "text", "content": plain})

        if match.group(1) is not None:
            # <thinking>
            parts.append({"type": "thinking", "content": match.group(1).strip()})
        elif match.group(3) is not None:
            # <decision importance="...">
            parts.append({
                "type": "decision",
                "content": match.group(3).strip(),
                "importance": match.group(2),
            })
        elif match.group(4) is not None:
            # <stage>
            parts.append({"type": "stage", "content": match.group(4).strip()})
        elif match.group(5) is not None:
            # <problem_statement>
            parts.append({"type": "problem_statement", "content": match.group(5).strip()})
        elif match.group(6) is not None:
            # <stage_findings>
            parts.append({"type": "stage_findings", "content": match.group(6).strip()})
        elif match.group(7) is not None:
            # <analysis_type>
            parts.append({"type": "analysis_type", "content": match.group(7).strip()})

        last_end = match.end()

    # Capture trailing plain text
    trailing = remaining[last_end:].strip()
    if trailing:
        parts.append({"type": "text", "content": trailing})

    # If nothing was parsed (LLM didn't use tags), return as plain text
    if not parts and text.strip():
        parts.append({"type": "text", "content": text.strip()})

    return parts


def extract_stage_directive(parts: list[dict]) -> Optional[str]:
    """Extract a <stage>...</stage> directive from parsed parts."""
    for part in parts:
        if part["type"] == "stage":
            return part["content"]
    return None


def extract_problem_statement(parts: list[dict]) -> Optional[str]:
    """Extract a <problem_statement>...</problem_statement> from parsed parts."""
    for part in parts:
        if part["type"] == "problem_statement":
            return part["content"]
    return None


def extract_stage_findings(parts: list[dict]) -> Optional[str]:
    """Extract a <stage_findings>...</stage_findings> from parsed parts."""
    for part in parts:
        if part["type"] == "stage_findings":
            return part["content"]
    return None


def extract_analysis_type(parts: list[dict]) -> Optional[str]:
    """Extract an <analysis_type>...</analysis_type> from parsed parts."""
    for part in parts:
        if part["type"] == "analysis_type":
            return part["content"]
    return None


def extract_hungry_verdict(text: str) -> dict:
    """Extract verdict and review from Hungry Agent output.

    Returns dict with:
      verdict: "PROCEED" | "INTERVENE" | None
      review:  str (the review content)
    """
    verdict_match = re.search(r'<verdict>(.*?)</verdict>', text, re.DOTALL)
    review_match = re.search(r'<review>(.*?)</review>', text, re.DOTALL)

    return {
        "verdict": verdict_match.group(1).strip() if verdict_match else None,
        "review": review_match.group(1).strip() if review_match else None,
    }
