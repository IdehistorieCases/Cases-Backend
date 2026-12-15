"""Regression checks for the reviewed Paris dialogue and negotiation contract."""
import pytest
from pydantic import ValidationError

from app.runtime.orchestrator import _narration_quality_issue_codes
from app.runtime.proposals import DelegationIssueResponse, NegotiationIssueUpdate
from app.runtime.versailles_dialogue import negotiation_editorial_guidance


def response(actor_id, stance="defer", counteroffer=None):
    return {
        "actor_id": actor_id,
        "stance": stance,
        "position": "Vi må kende vilkårene først.",
        "counteroffer": counteroffer,
    }


def update(action_type="discussion", responses=None):
    return {
        "issue_id": "french_security",
        "action_type": action_type,
        "player_action_excerpt": "Hvor længe skal garantien gælde?",
        "recommendation": "Rådgiveren spørger til varigheden.",
        "responses": responses if responses is not None else [
            response("france"), response("china")
        ],
        "consequence": "Varigheden er kommet på bordet.",
        "remaining_disagreement": "Ingen tidsgrænse er aftalt.",
    }


def test_editorial_guidance_is_scoped_to_the_reviewed_scenario():
    assert negotiation_editorial_guidance("other", "3.1-negotiation-ai") == ""
    assert negotiation_editorial_guidance("versailles-1919", "3.1-ai") == ""
    opening = negotiation_editorial_guidance(
        "versailles-1919", "3.1-negotiation-ai", opening=True
    )
    turns = negotiation_editorial_guidance("versailles-1919", "3.1-negotiation-ai")
    assert "fiktiv rådgiver" in opening
    assert "første skridt" in opening
    assert "Frankrigs delegation" in turns
    assert "Kinas delegation" in turns
    assert "betalingsplan" in turns and "Shandong" in turns
    assert "gentagelser" in turns and "sidespor" in turns


def test_discussion_preserves_deferred_responses():
    parsed = NegotiationIssueUpdate.model_validate(update())
    assert all(item.stance == "defer" for item in parsed.responses)


@pytest.mark.parametrize("stance", ["accept", "reject", "counter"])
def test_discussion_cannot_record_a_decision_or_counteroffer(stance):
    reply = response("france", stance, "En garanti på to år." if stance == "counter" else None)
    with pytest.raises(ValidationError, match="discussion requires deferred"):
        NegotiationIssueUpdate.model_validate(update(responses=[reply, response("china")]))


def test_counteroffer_requires_a_counter_stance_and_a_term():
    with pytest.raises(ValidationError, match="requires a counteroffer"):
        DelegationIssueResponse.model_validate(response("france", "counter"))
    with pytest.raises(ValidationError, match="only a counter response"):
        DelegationIssueResponse.model_validate(response("france", "defer", "To år."))
    parsed = NegotiationIssueUpdate.model_validate(update(
        "proposal", [response("france", "counter", "En garanti på to år."), response("china")]
    ))
    assert parsed.responses[0].counteroffer == "En garanti på to år."


def test_repeated_narration_is_detected_without_rejecting_repeated_player_input():
    previous = "Frankrig spørger til garantiens varighed. Kina vil kende proceduren."
    assert "repeated_previous_response" in _narration_quality_issue_codes(
        previous, [{"reply": previous}]
    )
    fresh = "Frankrig fastholder sit spørgsmål. Kina beder om taletid før afgørelsen."
    assert "repeated_previous_response" not in _narration_quality_issue_codes(
        fresh, [{"reply": previous, "action": "Hvor længe?"}]
    )
