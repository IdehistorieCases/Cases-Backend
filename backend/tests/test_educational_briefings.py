"""The learning release exposes authored context without leaking private notes."""

from datetime import date
from pathlib import Path
from types import SimpleNamespace

from app.runtime.initializer import PINNED_PRESENT_ACTOR_IDS
from app.runtime.versailles_dialogue import negotiation_editorial_guidance
from app.scenarios.learning_briefings import public_learning_briefings
from app.scenarios.loader import load_scenario

MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "scenarios/versailles-1919/3.3-learning-ai.yaml"
)


def _rows(loaded):
    return {
        item.key: SimpleNamespace(
            item_key=item.key,
            kind=item.kind,
            mode=item.mode,
            review_status=item.review_status,
            visibility=item.visibility,
            availability_date=item.availability_date,
            world_valid_from=item.world_valid_from,
            world_valid_to=item.world_valid_to,
            body=loaded.content_items[item.key],
        )
        for item in loaded.definition.content_items
    }


def test_learning_release_has_pinned_briefings_and_sources():
    loaded = load_scenario(MANIFEST)
    assert loaded.bundle_hash == MANIFEST.with_name(
        f"{MANIFEST.stem}_bundle.sha256"
    ).read_text(encoding="ascii").strip()
    briefings = public_learning_briefings(loaded.definition, _rows(loaded))
    assert {item["key"] for item in briefings} == {
        "briefing_overview", "briefing_french_security", "briefing_reparations", "briefing_shandong"
    }
    for item in briefings:
        assert item["role_ids"] == ["british_adviser"]
        assert any(line.startswith("https://") for line in item["body"].splitlines())
    assert PINNED_PRESENT_ACTOR_IDS[(loaded.definition.slug, loaded.definition.version)] == {
        "britain", "france", "china"
    }


def test_private_draft_postgame_and_future_briefings_are_not_public():
    loaded = load_scenario(MANIFEST)
    rows = _rows(loaded)
    rows["briefing_overview"].visibility = ["private_role"]
    rows["briefing_french_security"].review_status = "draft"
    rows["briefing_reparations"].mode = "postgame"
    rows["briefing_shandong"].availability_date = date(1919, 4, 2)
    assert public_learning_briefings(loaded.definition, rows) == []


def test_learning_guidance_is_scoped_and_preserves_older_release():
    guidance = negotiation_editorial_guidance("versailles-1919", "3.3-learning-ai")
    assert "reelt valg" in guidance and "Kina" in guidance and "Frankrig" in guidance
    assert "Spilvejledning til læringsudgaven" not in negotiation_editorial_guidance(
        "versailles-1919", "3.1-negotiation-ai"
    )
    assert negotiation_editorial_guidance("another-case", "3.3-learning-ai") == ""
    opening = negotiation_editorial_guidance("versailles-1919", "3.3-learning-ai", opening=True)
    assert "Spilleren har endnu ikke foreslået" in opening
