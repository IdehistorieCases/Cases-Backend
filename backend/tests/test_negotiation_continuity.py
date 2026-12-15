from copy import deepcopy

from app.runtime.continuity import issue_continuity


def update(kind, turn, stance, recommendation="Forslag om havnen"):
    return {
        "action_type": kind,
        "turn_number": turn,
        "player_action_excerpt": "Drøft havnen",
        "recommendation": recommendation,
        "status": "contested",
        "authority": "advisory",
        "binding_status": "non_binding",
        "responses": [
            {"actor_id": "france", "stance": stance, "position": "Fransk svar",
             "counteroffer": "En ændring" if stance == "counter" else None}
        ],
    }


def test_proposal_survives_many_later_discussions():
    issue = {"history": [update("proposal", 1, "counter")] + [
        update("discussion", turn, "defer", "Et spørgsmål") for turn in range(2, 9)
    ]}
    original = deepcopy(issue)
    memory = issue_continuity(issue)
    assert memory["last_proposal"]["turn_number"] == 1
    assert memory["last_proposal"]["responses"][0]["stance"] == "counter"
    assert memory["last_proposal"]["responses"][0]["counteroffer"] == "En ændring"
    assert memory["latest_discussion"]["turn_number"] == 8
    assert issue == original


def test_new_proposal_and_separate_issues_do_not_mix():
    first = {"history": [update("proposal", 1, "reject"), update("proposal", 4, "accept")]}
    second = {"history": [update("discussion", 3, "defer")]}
    assert issue_continuity(first)["last_proposal"]["turn_number"] == 4
    assert issue_continuity(first)["latest_discussion"] is None
    assert issue_continuity(second)["last_proposal"] is None
    assert issue_continuity(second)["latest_discussion"]["turn_number"] == 3


def test_memory_is_bounded_and_handles_missing_history():
    assert issue_continuity({}) == {"last_proposal": None, "latest_discussion": None}
    event = update("proposal", 1, "counter", "x" * 5000)
    event["responses"] *= 30
    event["responses"][0]["position"] = "y" * 5000
    memory = issue_continuity({"history": [None, event]})["last_proposal"]
    assert len(memory["recommendation"]) <= 601
    assert len(memory["responses"]) == 16
    assert len(memory["responses"][0]["position"]) <= 201


def test_prompt_projection_uses_full_history_without_mutating_state():
    from app.runtime.orchestrator import _bounded_prompt_state

    state = {"negotiation_issues": [{
        "id": "harbour",
        "current_recommendation": "Et spørgsmål",
        "history": [update("proposal", 1, "counter")] + [
            update("discussion", turn, "defer") for turn in range(2, 9)
        ],
    }]}
    original = deepcopy(state)
    projected = _bounded_prompt_state(state)["negotiation_issues"][0]
    assert "history" not in projected
    assert projected["continuity"]["last_proposal"]["turn_number"] == 1
    assert projected["continuity"]["latest_discussion"]["turn_number"] == 8
    assert state == original
