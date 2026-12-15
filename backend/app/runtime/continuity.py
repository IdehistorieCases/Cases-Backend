"""Compact, issue-scoped negotiation memory for the narrator.

The persisted event projection remains the source of truth. This view preserves
the last proposal even when later discussions update the issue's display fields.
"""
from __future__ import annotations


def _clip(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return value if len(value) <= limit else value[:limit] + "…"


def _update_view(update: dict) -> dict:
    responses = update.get("responses", [])
    return {
        "turn_number": update.get("turn_number"),
        "player_action_excerpt": _clip(update.get("player_action_excerpt"), 450),
        "recommendation": _clip(update.get("recommendation"), 600),
        "status": update.get("status"),
        "authority": update.get("authority"),
        "binding_status": update.get("binding_status"),
        "responses": [
            {
                "actor_id": response.get("actor_id"),
                "stance": response.get("stance"),
                "position": _clip(response.get("position"), 200),
                "counteroffer": _clip(response.get("counteroffer"), 280),
            }
            for response in (responses[:16] if isinstance(responses, list) else [])
            if isinstance(response, dict)
        ],
    }


def issue_continuity(issue: dict) -> dict:
    """Return bounded memory without mutating the persisted issue."""
    history = issue.get("history", [])
    updates = [item for item in history if isinstance(item, dict)] if isinstance(history, list) else []
    proposal = next((item for item in reversed(updates) if item.get("action_type") == "proposal"), None)
    discussion = next((item for item in reversed(updates) if item.get("action_type") == "discussion"), None)
    return {
        "last_proposal": _update_view(proposal) if proposal else None,
        "latest_discussion": _update_view(discussion) if discussion else None,
    }
