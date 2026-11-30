"""Fast unit tests for safe intent routing and conditional drill-down execution."""
import json

import supervisor


def test_general_question_routes_to_no_specialist_tools(monkeypatch):
    monkeypatch.setattr(
        supervisor, "call_llm",
        lambda *a, **k: json.dumps({
            "needs_sql": False, "needs_ml": False,
            "ml_type": None, "needs_rag": False,
        }),
    )
    decision = supervisor.classify("Explain the difference between precision and recall.")
    assert decision.needs_sql is False
    assert decision.needs_ml is False
    assert decision.needs_rag is False


def test_business_metric_question_can_route_to_sql(monkeypatch):
    monkeypatch.setattr(
        supervisor, "call_llm",
        lambda *a, **k: json.dumps({
            "needs_sql": True, "needs_ml": False,
            "ml_type": None, "needs_rag": False,
        }),
    )
    decision = supervisor.classify("Show monthly revenue for 2024.")
    assert decision.needs_sql is True


def test_invalid_classifier_output_fails_closed(monkeypatch):
    monkeypatch.setattr(supervisor, "call_llm", lambda *a, **k: "not json")
    monkeypatch.setattr(supervisor.audit, "log_event", lambda *a, **k: True)
    decision = supervisor.classify("Show customer revenue.")
    assert decision.needs_sql is False
    assert decision.needs_ml is False
    assert decision.needs_rag is False


def test_classifier_rejects_invalid_ml_task(monkeypatch):
    monkeypatch.setattr(
        supervisor, "call_llm",
        lambda *a, **k: json.dumps({
            "needs_sql": False, "needs_ml": True,
            "ml_type": "invented_model", "needs_rag": False,
        }),
    )
    monkeypatch.setattr(supervisor.audit, "log_event", lambda *a, **k: True)
    decision = supervisor.classify("Predict something.")
    assert decision.needs_sql is False
    assert decision.needs_ml is False
    assert decision.ml_type is None


def test_drilldown_gate_requires_explicit_metric_change_question():
    assert supervisor._needs_change_drilldown("Why did revenue fall in February 2023?")
    assert supervisor._needs_change_drilldown("Explain the increase in sales.")
    assert not supervisor._needs_change_drilldown("Show monthly revenue.")
    assert not supervisor._needs_change_drilldown("Explain what a random forest is.")
