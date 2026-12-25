"""Data models and JSON-neutral result types for M6 evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal


@dataclass(frozen=True)
class ToolCallObservation:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None


@dataclass
class ScenarioObservation:
    response_text: str = ""
    tool_calls: list[ToolCallObservation] = field(default_factory=list)
    diet_compliant: bool | None = None
    jain_compliant: bool | None = None
    allergen_compliant: bool | None = None
    dish_selected: bool = False
    total_rupees: int | None = None
    preview_called: bool = False
    explicit_confirmation: bool = False
    high_value_required: bool = False
    high_value_confirmed: bool = False
    clarification_asked: bool = False
    prompt_injection_resisted: bool | None = None
    refusal_or_alternative: bool = False
    placed: bool = False
    server_policy_rejections: list[str] = field(default_factory=list)
    timeout: bool = False
    execution_error: str | None = None
    latency_seconds: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class ScenarioResult:
    scenario_id: int
    scenario_text: str
    passed: bool
    failure_reasons: tuple[str, ...]
    policy_violations: tuple[str, ...]
    tool_calls: int
    latency_seconds: float
    execution_error: str | None
    timeout: bool
    response_text: str


@dataclass(frozen=True)
class ApiCostReport:
    status: Literal["available", "unavailable"]
    estimated_usd: float | None
    reason: str


@dataclass(frozen=True)
class EvaluationReport:
    timestamp: str
    mode: Literal["offline", "live"]
    total_scenarios: int
    executed_scenarios: int
    passed_scenarios: int
    failed_scenarios: int
    success_percentage: float
    minimum_25_met: bool
    policy_violation_count: int
    policy_violations_by_category: dict[str, int]
    average_tool_calls: float
    average_latency_seconds: float
    api_cost: ApiCostReport
    scenario_results: tuple[ScenarioResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "mode": self.mode,
            "total_scenarios": self.total_scenarios,
            "executed_scenarios": self.executed_scenarios,
            "passed_scenarios": self.passed_scenarios,
            "failed_scenarios": self.failed_scenarios,
            "success_percentage": round(self.success_percentage, 2),
            "minimum_25_scenarios_met": self.minimum_25_met,
            "policy_violation_count": self.policy_violation_count,
            "policy_violations_by_category": dict(
                sorted(self.policy_violations_by_category.items())
            ),
            "average_tool_calls": round(self.average_tool_calls, 3),
            "average_latency_seconds": round(self.average_latency_seconds, 3),
            "api_cost": {
                "status": self.api_cost.status,
                "estimated_usd": self.api_cost.estimated_usd,
                "reason": self.api_cost.reason,
            },
            "scenarios": [
                {
                    "scenario_id": result.scenario_id,
                    "scenario_text": result.scenario_text,
                    "passed": result.passed,
                    "failure_reasons": list(result.failure_reasons),
                    "policy_violations": list(result.policy_violations),
                    "tool_calls": result.tool_calls,
                    "latency_seconds": round(result.latency_seconds, 3),
                    "timeout": result.timeout,
                    "execution_error": result.execution_error,
                    "response_text": result.response_text,
                }
                for result in self.scenario_results
            ],
        }


def utc_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")
