"""Project reviewed, player-visible author briefings for the game interface."""

from datetime import date

from app.db.models import ScenarioContentItem
from app.scenarios.schema_v2 import ScenarioDefinitionV2


def public_learning_briefings(
    definition: ScenarioDefinitionV2, rows: dict[str, ScenarioContentItem]
) -> list[dict]:
    """Return only opening-time gameplay material intended for playable roles.

    These are author notes, never citation-ready historical evidence.
    """
    playable = {role.id for role in definition.roles if role.playable}
    opening_date: date = definition.chronology.opening_date
    result = []
    for item in definition.content_items:
        row = rows[item.key]
        visible_roles = sorted(playable.intersection(row.visibility or playable))
        if (
            row.kind != "player_briefing"
            or row.mode != "gameplay"
            or row.review_status != "author_reviewed"
            or not visible_roles
            or (row.availability_date and row.availability_date > opening_date)
            or (row.world_valid_from and row.world_valid_from > opening_date)
            or (row.world_valid_to and row.world_valid_to < opening_date)
        ):
            continue
        result.append({"key": row.item_key, "body": row.body, "role_ids": visible_roles})
    return result
