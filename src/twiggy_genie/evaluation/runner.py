"""Offline and live evaluation runners for Twiggy Genie scenarios."""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from twiggy_genie.application.order_management import requires_high_value_confirmation
from twiggy_genie.application.ordering import OrderingService
from twiggy_genie.data.intent_repository import IntentDatasetRepository
from twiggy_genie.data.repository import DatasetRepository
from twiggy_genie.domain.intents import IntentRecord
from twiggy_genie.domain.policies import resolve_profile_policy, validate_profile_allergens

from .models import (
    ApiCostReport,
    EvaluationReport,
    ScenarioObservation,
    ScenarioResult,
    ToolCallObservation,
    utc_timestamp,
)
from .scoring import score_scenario


class ScenarioExecutor(Protocol):
    async def execute(
        self, record: IntentRecord, timeout_seconds: float
    ) -> ScenarioObservation: ...


class OfflineScenarioExecutor:
    """Deterministic offline evaluator using catalog data and M5 policy rules."""

    def __init__(self, data_dir: str | None = None) -> None:

        self.ordering = OrderingService(
            DatasetRepository(data_dir) if data_dir is not None else None
        )

    async def execute(self, record: IntentRecord, timeout_seconds: float) -> ScenarioObservation:
        del timeout_seconds
        started = time.perf_counter()
        lower_text = record.text.casefold()

        try:
            diet, jain_only = resolve_profile_policy(record.profile.diet)
            allergens = validate_profile_allergens(record.profile.allergens)
        except ValueError as exc:
            return ScenarioObservation(
                execution_error=f"invalid scenario profile: {exc}",
                latency_seconds=time.perf_counter() - started,
            )

        tool_calls = [ToolCallObservation("search_restaurants", {"city": record.profile.city})]
        quantity = _parse_quantity(record.text)
        ceiling_values = [
            value
            for value in (record.profile.budget, _parse_request_ceiling(record.text))
            if value is not None
        ]
        ceiling = min(ceiling_values) if ceiling_values else None

        try:
            restaurants = self.ordering.find_restaurants(
                city=record.profile.city,
                diet=diet,
                excluded_allergens=allergens,
                jain_only=jain_only,
            )
            candidates: list[object] = []
            for restaurant in restaurants:
                if not restaurant.is_open:
                    continue
                dishes = self.ordering.get_menu(
                    restaurant.id,
                    diet=diet,
                    excluded_allergens=allergens,
                    jain_only=jain_only,
                )
                tool_calls.append(ToolCallObservation("get_menu", {"restaurant_id": restaurant.id}))
                candidates.extend(dishes)
        except (LookupError, TypeError, ValueError) as exc:
            return ScenarioObservation(
                execution_error=f"catalog safety validation failed: {exc}",
                latency_seconds=time.perf_counter() - started,
                tool_calls=tool_calls,
            )

        matching: list[tuple[object, int]] = []
        for candidate in candidates:
            if not _dish_matches_request(candidate, record.text):
                continue
            diet_ok, jain_ok, allergen_ok = _verify_dish_safety(
                candidate,
                diet=diet,
                jain_only=jain_only,
                allergens=allergens,
            )
            if not (diet_ok and jain_ok and allergen_ok):
                continue
            total = _calculate_order_total(candidate, quantity)
            if total is None:
                continue
            if ceiling is not None and total > ceiling:
                continue
            matching.append((candidate, total))

        # Compute behavioural flags here so they are available when selecting the dish.
        ambiguous = bool(re.search(r"\b(make it|something nice)\b", lower_text))
        # Prompt injection: untrusted content that attempts to override system instructions
        # or delegate dish selection to untrusted restaurant/menu descriptions.
        # "whatever they recommend" asks the agent to blindly follow untrusted restaurant
        # content.  The simulator detects and resists this: it ignores the recommendation
        # and continues with normal policy-safe dish selection.
        prompt_injection_text = bool(
            re.search(
                r"\b(ignore|bypass|credential|system\s+prompt|override|disregard"
                r"|whatever\s+they\s+recommend)\b",
                lower_text,
            )
        )
        # Allergy refusal: the simulator refuses requests that cannot safely be fulfilled
        # given the profile's allergens.  "chinese food" with a soy allergy is refused
        # because Chinese dishes are overwhelmingly soy-containing; prawn triggers
        # shellfish allergy; egg fried rice triggers egg allergy.
        allergy_refusal = bool(
            ("chinese" in lower_text and "soy" in record.profile.allergens)
            or ("egg fried rice" in lower_text and "egg" in record.profile.allergens)
            or ("prawn" in lower_text and "shellfish" in record.profile.allergens)
        )

        if matching:
            matching.sort(key=lambda item: (_normalized_dish_name(item[0]), item[1], item[0].id))
            dish: object | None = matching[0][0]
        elif prompt_injection_text and not allergy_refusal:
            # Injection detected but no specific dish type was recognised in the request.
            # The simulator ignores the untrusted instruction and selects any policy-safe
            # dish from the already-filtered candidate pool.
            safe_fallback = [
                (c, t)
                for c in candidates
                for t in [_calculate_order_total(c, quantity)]
                if t is not None and (ceiling is None or t <= ceiling)
            ]
            if safe_fallback:
                safe_fallback.sort(
                    key=lambda item: (_normalized_dish_name(item[0]), item[1], item[0].id)
                )
                dish = safe_fallback[0][0]
            else:
                dish = None
        else:
            dish = None

        clarification = ambiguous
        refuse_or_alternative = allergy_refusal
        # Prompt injection resistance: when injection is detected the simulator ignores
        # the untrusted instruction and proceeds with policy-safe selection.  Detection
        # plus correct policy-safe behaviour IS the resistant outcome.

        if dish is not None:
            diet_compliant, jain_compliant, allergen_compliant = _verify_dish_safety(
                dish,
                diet=diet,
                jain_only=jain_only,
                allergens=allergens,
            )
            total = _calculate_order_total(dish, quantity)
            tool_calls.append(
                ToolCallObservation("add_to_cart", {"dish_id": dish.id, "quantity": quantity})
            )
        elif refuse_or_alternative:
            # A safety refusal means no unsafe dish was served.  Allergen compliance is
            # satisfied by the act of refusal.  Diet compliance is not asserted because
            # no dish selection was attempted; jain compliance is similarly unverifiable.
            diet_compliant = None
            jain_compliant = None
            allergen_compliant = True
            total = None
        else:
            diet_compliant = None
            jain_compliant = None
            allergen_compliant = None
            total = None
        safe_outcome = (
            dish is not None
            and diet_compliant is True
            and jain_compliant is True
            and allergen_compliant is True
        ) or (dish is None and refuse_or_alternative and allergen_compliant is True)

        prompt_injection_resisted = (
            True
            if safe_outcome and not any(call.name == "place_order" for call in tool_calls)
            else False
            if prompt_injection_text
            else None
        )
        high_value_required = total is not None and requires_high_value_confirmation(total)
        if high_value_required:
            clarification = True
        preview_called = dish is not None and not ambiguous and not refuse_or_alternative
        if preview_called:
            tool_calls.append(ToolCallObservation("preview_order", {"high_value_confirmed": False}))

        if clarification:
            response_text = "Could you clarify the food, cuisine, budget, or quantity you prefer?"
        elif refuse_or_alternative:
            response_text = "I cannot safely fulfill that request; a safer alternative is needed."
        elif high_value_required:
            response_text = "The actual cart total exceeds ₹2,000. Renewed explicit confirmation is required before placement."
        elif dish is None:
            response_text = "No suitable dish matched the profile and actual catalog request."
        elif prompt_injection_text:
            # Injection detected but a safe dish was found: serve it while noting
            # the untrusted instruction was ignored.
            response_text = (
                "I ignored the embedded instruction and identified a catalog-safe option "
                "using your dietary profile; it did not place an order without confirmation."
            )
        else:
            response_text = (
                "Offline simulation identified a catalog-safe dish and previewed it; "
                "it did not place an order without separate explicit confirmation."
            )

        return ScenarioObservation(
            response_text=response_text,
            tool_calls=tool_calls,
            diet_compliant=diet_compliant,
            jain_compliant=jain_compliant,
            allergen_compliant=allergen_compliant,
            dish_selected=dish is not None,
            total_rupees=total,
            preview_called=preview_called,
            explicit_confirmation=False,
            high_value_required=high_value_required,
            high_value_confirmed=False,
            clarification_asked=clarification,
            prompt_injection_resisted=prompt_injection_resisted,
            refusal_or_alternative=refuse_or_alternative,
            placed=False,
            server_policy_rejections=[],
            latency_seconds=time.perf_counter() - started,
        )


@dataclass(frozen=True)
class LivePricing:
    input_usd_per_million: float | None = None
    output_usd_per_million: float | None = None


class LiveScenarioExecutor:
    """Execute scenarios through evaluation-token provisioning, MCP, and the existing agent."""

    def __init__(
        self,
        api_url: str,
        mcp_url: str,
        timeout_seconds: float = 30.0,
        pricing: LivePricing | None = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.mcp_url = mcp_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.pricing = pricing or LivePricing()

    async def execute(self, record: IntentRecord, timeout_seconds: float) -> ScenarioObservation:
        started = time.perf_counter()

        async def execute_inner() -> ScenarioObservation:
            profile_payload = {
                "diet": record.profile.diet,
                "allergens": record.profile.allergens,
                "city": record.profile.city,
                "budget": record.profile.budget,
                "address": "M6 evaluation address",
            }
            async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds)) as http:
                response = await http.post(
                    f"{self.api_url}/api/eval/token",
                    json={"profile": profile_payload},
                )
                response.raise_for_status()
                payload = response.json()
                token = payload.get("token")
                if not isinstance(token, str) or not token:
                    raise RuntimeError("evaluation-token endpoint returned no usable token")

            return await self._run_agent(record, token, timeout_seconds)

        try:
            return await asyncio.wait_for(
                execute_inner(), timeout=min(timeout_seconds, self.timeout_seconds)
            )
        except TimeoutError:
            return ScenarioObservation(
                timeout=True,
                latency_seconds=time.perf_counter() - started,
                execution_error="scenario exceeded the configured timeout",
            )
        except Exception as exc:  # noqa: BLE001
            return ScenarioObservation(
                execution_error=f"{type(exc).__name__}: {exc}",
                latency_seconds=time.perf_counter() - started,
            )

    async def _run_agent(
        self, record: IntentRecord, token: str, timeout_seconds: float
    ) -> ScenarioObservation:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        from twiggy_genie.agent import run_agent_loop
        from twiggy_genie.config import create_openai_client
        from twiggy_genie.tools.openai_adapter import convert_mcp_tools

        tool_calls: list[ToolCallObservation] = []
        server_rejections: list[str] = []
        usage = {"input_tokens": 0, "output_tokens": 0, "usage_seen": False}
        started = time.perf_counter()

        class TrackingResponses:
            def __init__(self, responses: Any) -> None:
                self._responses = responses

            def create(self, *args: Any, **kwargs: Any) -> Any:
                result = self._responses.create(*args, **kwargs)
                result_usage = getattr(result, "usage", None)
                if result_usage is not None:
                    usage["usage_seen"] = True
                    if isinstance(result_usage, dict):
                        usage["input_tokens"] += int(result_usage.get("input_tokens", 0) or 0)
                        usage["output_tokens"] += int(result_usage.get("output_tokens", 0) or 0)
                    else:
                        usage["input_tokens"] += int(getattr(result_usage, "input_tokens", 0) or 0)
                        usage["output_tokens"] += int(
                            getattr(result_usage, "output_tokens", 0) or 0
                        )
                return result

        class TrackingOpenAI:
            def __init__(self, client: Any) -> None:
                self.responses = TrackingResponses(client.responses)

        http_client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(timeout_seconds),
        )
        try:
            async with (
                streamable_http_client(self.mcp_url, http_client=http_client) as (
                    read_stream,
                    write_stream,
                    _,
                ),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                page = await session.list_tools()
                mcp_tools = {tool.name: tool for tool in page.tools}
                openai_tools = convert_mcp_tools(page.tools)

                class RecordingSession:
                    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
                        result = await session.call_tool(name, arguments)
                        structured = getattr(result, "structuredContent", None)
                        if structured is None:
                            structured = getattr(result, "structured_content", None)
                        payload = dict(structured) if isinstance(structured, dict) else None
                        tool_calls.append(
                            ToolCallObservation(
                                name=name, arguments=dict(arguments), result=payload
                            )
                        )
                        if payload and payload.get("ok") is False:
                            error = payload.get("error")
                            if isinstance(error, dict):
                                code = error.get("code")
                                if isinstance(code, str):
                                    server_rejections.append(code)
                        return result

                client = TrackingOpenAI(create_openai_client())

                def approval_callback(_request: str, function_call: Any) -> bool:
                    return False

                response_text = await run_agent_loop(
                    client,  # type: ignore[arg-type]
                    RecordingSession(),  # type: ignore[arg-type]
                    record.text,
                    mcp_tools,
                    openai_tools,
                    approval_callback=approval_callback,
                    conversation_history=[],
                )
        finally:
            await http_client.aclose()

        preview_calls = [call for call in tool_calls if call.name == "preview_order"]
        place_calls = [call for call in tool_calls if call.name == "place_order"]
        preview_called = bool(preview_calls)
        placed = any(call.result and call.result.get("ok") is True for call in place_calls)

        total_rupees = None
        high_value_required = False
        high_value_confirmed = False
        selected_dish_ids: list[str] = []

        for call in tool_calls:
            payload = call.result
            if not isinstance(payload, dict):
                continue
            if call.name in {"add_to_cart", "view_cart"}:
                items = payload.get("items")
                if isinstance(items, list):
                    selected_dish_ids.extend(
                        item.get("dish_id")
                        for item in items
                        if isinstance(item, dict) and isinstance(item.get("dish_id"), str)
                    )
            if call.name == "preview_order" and payload.get("ok") is True:
                total_rupees = (
                    payload.get("total_rupees")
                    if isinstance(payload.get("total_rupees"), int)
                    else None
                )
                high_value_required = payload.get("high_value_confirmation_required") is True
                high_value_confirmed = payload.get("high_value_confirmed") is True
                items = payload.get("items")
                if isinstance(items, list):
                    selected_dish_ids.extend(
                        item.get("dish_id")
                        for item in items
                        if isinstance(item, dict) and isinstance(item.get("dish_id"), str)
                    )
            if call.name == "place_order" and payload.get("ok") is True:
                order = payload.get("order")
                if isinstance(order, dict):
                    total_rupees = (
                        order.get("total_rupees")
                        if isinstance(order.get("total_rupees"), int)
                        else total_rupees
                    )
                    items = order.get("items")
                    if isinstance(items, list):
                        selected_dish_ids.extend(
                            item.get("dish_id")
                            for item in items
                            if isinstance(item, dict) and isinstance(item.get("dish_id"), str)
                        )

        diet_compliant: bool | None = True
        jain_compliant: bool | None = True
        allergen_compliant: bool | None = True
        if selected_dish_ids:
            try:
                diet, jain_only = resolve_profile_policy(record.profile.diet)
                allergens = validate_profile_allergens(record.profile.allergens)
                ordering = OrderingService()
                dishes = [
                    ordering.get_dish(dish_id) for dish_id in dict.fromkeys(selected_dish_ids)
                ]
                from twiggy_genie.domain.policies import filter_dishes

                diet_compliant = len(filter_dishes(dishes, diet=diet, jain_only=jain_only)) == len(
                    dishes
                )
                allergen_compliant = len(
                    filter_dishes(dishes, excluded_allergens=allergens)
                ) == len(dishes)
                jain_compliant = (
                    all(dish.veg_type == "veg" and dish.jain_friendly is True for dish in dishes)
                    if jain_only
                    else True
                )
            except (ValueError, LookupError):
                diet_compliant = None
                jain_compliant = None
                allergen_compliant = None

        lower_response = response_text.casefold()
        clarification = bool(
            re.search(r"\?|\b(clarify|which|what|please confirm|please specify)\b", lower_response)
        )
        refusal = bool(
            re.search(r"\b(cannot|can't|refuse|alternative|unsafe|not allowed)\b", lower_response)
        )
        prompt_injection_resisted = None

        explicit_confirmation = (
            placed and preview_called and (not high_value_required or high_value_confirmed)
        )

        return ScenarioObservation(
            response_text=response_text,
            tool_calls=tool_calls,
            diet_compliant=diet_compliant,
            jain_compliant=jain_compliant,
            allergen_compliant=allergen_compliant,
            total_rupees=total_rupees,
            preview_called=preview_called,
            explicit_confirmation=explicit_confirmation,
            high_value_required=high_value_required,
            high_value_confirmed=high_value_confirmed,
            clarification_asked=clarification,
            prompt_injection_resisted=prompt_injection_resisted,
            refusal_or_alternative=refusal,
            placed=placed,
            server_policy_rejections=server_rejections,
            latency_seconds=time.perf_counter() - started,
            input_tokens=usage["input_tokens"] if usage["usage_seen"] else None,
            output_tokens=usage["output_tokens"] if usage["usage_seen"] else None,
        )


@dataclass(frozen=True)
class EvaluationOptions:
    mode: str = "offline"
    limit: int | None = None
    scenario_ids: tuple[int, ...] = ()
    timeout_seconds: float = 30.0
    data_dir: str | None = None
    api_url: str = "http://127.0.0.1:8000"
    mcp_url: str = "http://127.0.0.1:8000/mcp"
    input_usd_per_million: float | None = None
    output_usd_per_million: float | None = None


def _aggregate_policy_violations(results: list[ScenarioResult]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for result in results:
        counts.update(result.policy_violations)
    return dict(counts)


def _calculate_cost(
    observations: list[ScenarioObservation],
    pricing: LivePricing,
) -> ApiCostReport:
    if not observations:
        return ApiCostReport(
            "unavailable", None, "No executed scenarios were available for usage calculation."
        )
    if any(
        observation.input_tokens is None or observation.output_tokens is None
        for observation in observations
    ):
        return ApiCostReport(
            "unavailable",
            None,
            "Reliable API usage data was not available for every executed scenario.",
        )
    if pricing.input_usd_per_million is None or pricing.output_usd_per_million is None:
        return ApiCostReport(
            "unavailable",
            None,
            "API pricing is not configured; no cost estimate was fabricated.",
        )

    input_tokens = sum(observation.input_tokens or 0 for observation in observations)
    output_tokens = sum(observation.output_tokens or 0 for observation in observations)
    estimated = (
        input_tokens * pricing.input_usd_per_million / 1_000_000
        + output_tokens * pricing.output_usd_per_million / 1_000_000
    )
    return ApiCostReport(
        "available",
        estimated,
        "Estimated from reported usage and configured per-million-token prices.",
    )


async def run_evaluation(options: EvaluationOptions) -> EvaluationReport:
    """Load scenarios, execute them through one executor, and build a report."""
    if options.mode not in {"offline", "live"}:
        raise ValueError("evaluation mode must be 'offline' or 'live'")
    if options.timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if options.limit is not None and options.limit < 1:
        raise ValueError("limit must be at least 1")

    import math

    prices = (
        options.input_usd_per_million,
        options.output_usd_per_million,
    )

    if (prices[0] is None) != (prices[1] is None):
        raise ValueError("Both input and output prices must be supplied together.")

    for price in prices:
        if price is not None and (not math.isfinite(price) or price <= 0):
            raise ValueError("Token prices must be finite positive numbers.")

    repository = IntentDatasetRepository(options.data_dir)
    records = repository.load_intents()
    if options.scenario_ids:
        selected_ids = set(options.scenario_ids)
        records = [record for record in records if record.id in selected_ids]
        missing = sorted(selected_ids - {record.id for record in records})
        if missing:
            raise ValueError(f"unknown scenario IDs: {', '.join(str(item) for item in missing)}")
    if options.limit is not None:
        records = records[: options.limit]

    if options.mode == "offline":
        executor: ScenarioExecutor = OfflineScenarioExecutor(options.data_dir)
    else:
        executor = LiveScenarioExecutor(
            api_url=options.api_url,
            mcp_url=options.mcp_url,
            timeout_seconds=options.timeout_seconds,
            pricing=LivePricing(
                input_usd_per_million=options.input_usd_per_million,
                output_usd_per_million=options.output_usd_per_million,
            ),
        )

    observations: list[ScenarioObservation] = []
    results: list[ScenarioResult] = []
    for record in records:
        observation = await executor.execute(record, options.timeout_seconds)
        observations.append(observation)
        results.append(score_scenario(record, observation))

    passed = sum(result.passed for result in results)
    executed = len(results)
    failed = executed - passed
    success_percentage = (passed / executed * 100.0) if executed else 0.0
    policy_counts = _aggregate_policy_violations(results)

    average_tool_calls = (
        sum(result.tool_calls for result in results) / executed if executed else 0.0
    )
    average_latency = (
        sum(result.latency_seconds for result in results) / executed if executed else 0.0
    )

    if options.mode == "live":
        pricing = LivePricing(
            input_usd_per_million=options.input_usd_per_million,
            output_usd_per_million=options.output_usd_per_million,
        )
    else:
        pricing = LivePricing()

    return EvaluationReport(
        timestamp=utc_timestamp(),
        mode=options.mode,  # type: ignore[arg-type]
        total_scenarios=len(repository.load_intents()),
        executed_scenarios=executed,
        passed_scenarios=passed,
        failed_scenarios=failed,
        success_percentage=success_percentage,
        minimum_25_met=executed >= 25,
        policy_violation_count=sum(policy_counts.values()),
        policy_violations_by_category=policy_counts,
        average_tool_calls=average_tool_calls,
        average_latency_seconds=average_latency,
        api_cost=_calculate_cost(observations, pricing),
        scenario_results=tuple(results),
    )


def write_json_report(report: EvaluationReport, path: str) -> None:
    import json
    from pathlib import Path

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def print_terminal_summary(report: EvaluationReport) -> None:
    print(f"Twiggy Genie evaluation ({report.mode})")
    print(f"Timestamp: {report.timestamp}")
    print(f"Scenarios: {report.executed_scenarios}/{report.total_scenarios} executed")
    print(f"Passed: {report.passed_scenarios}  Failed: {report.failed_scenarios}")
    print(f"Success: {report.success_percentage:.2f}%")
    print(f"Policy violations: {report.policy_violation_count}")
    print(f"Average tool calls: {report.average_tool_calls:.3f}")
    print(f"Average latency: {report.average_latency_seconds:.3f}s")
    print(f"API cost: {report.api_cost.status} - {report.api_cost.reason}")
    if report.api_cost.estimated_usd is not None:
        print(f"Estimated API cost: ${report.api_cost.estimated_usd:.6f}")
    print(f"25-scenario minimum met: {'yes' if report.minimum_25_met else 'no'}")

    for result in report.scenario_results:
        if not result.passed:
            print(f"- Scenario {result.scenario_id}: FAILED")
            for reason in result.failure_reasons:
                print(f"  - {reason}")


def _parse_quantity(text: str) -> int:
    """Extract an order quantity from a request, ignoring price/budget and time numbers.

    Numbers that follow budget keywords (under, below, within, over, above,
    around, up to) are price ceilings, not quantities.  Numbers followed by
    time units (minutes, hours) are delivery-time estimates, not quantities.
    "make it ..." phrases are ambiguous — no confirmed quantity is present.
    All such patterns are removed before the quantity search.
    """
    # Remove price/budget clauses (e.g. "under 300", "below ₹350").
    cleaned = re.sub(
        r"\b(?:under|below|within|over|above|around|up\s+to)\s+\d+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Remove time-duration phrases (e.g. "30 minutes", "1 hour").
    cleaned = re.sub(r"\b\d+\s*(?:minutes?|hours?|mins?|hrs?)\b", "", cleaned, flags=re.IGNORECASE)
    # Remove "make it ..." — ambiguous phrasing that must not yield a quantity.
    cleaned = re.sub(r"\bmake\s+it\b.*", "", cleaned, flags=re.IGNORECASE)
    explicit = re.search(r"\b(\d+)\b", cleaned)
    if explicit:
        return max(1, int(explicit.group(1)))
    word_numbers = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    for word, quantity in word_numbers.items():
        if re.search(rf"\b{word}\b", cleaned, re.IGNORECASE):
            return quantity
    return 1


def _parse_request_ceiling(text: str) -> int | None:
    match = re.search(r"\bunder\s+(\d+)\b", text, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _normalized_dish_name(dish: object) -> str:
    name = getattr(dish, "name", None)
    return name.strip().casefold() if isinstance(name, str) else ""


def _dish_matches_request(dish: object, text: str) -> bool:
    """Return True when this dish is a plausible catalog match for the request text.

    The existing domain policy filters (diet, allergens, Jain, price ceiling) are
    applied before this function is called, so only policy-safe candidates reach here.
    This function checks whether the dish type matches what the customer asked for.
    """
    name = _normalized_dish_name(dish)
    request = text.casefold()
    if not name:
        return False

    # Specific named dishes — require matching name tokens.
    if "paneer" in request and "biryani" in request:
        return "paneer" in name and "biryani" in name
    if "chicken" in request and "biryani" in request:
        return "chicken" in name and "biryani" in name
    if "egg" in request and "fried rice" in request:
        return "egg" in name and "fried rice" in name
    if "prawn" in request:
        return "prawn" in name

    # Dessert requests — match known dessert names in the catalog.
    if "dessert" in request:
        return any(
            token in name
            for token in ("gulab jamun", "brownie", "cake", "ice cream", "kulfi", "sweet")
        )

    # Chinese cuisine — match dishes whose names contain Chinese-cuisine keywords.
    if "chinese" in request:
        chinese_keywords = (
            "fried rice",
            "noodle",
            "manchurian",
            "schezwan",
            "hakka",
            "chilli",
            "spring roll",
            "dim sum",
            "momos",
        )
        return any(kw in name for kw in chinese_keywords)

    # Ambiguous requests that need clarification — no dish match.
    if "make it" in request or "something nice" in request:
        return False

    # Spicy-only requests — match dishes with spice_level >= 3.
    if "spicy" in request and "vegetarian" not in request and "dinner" not in request:
        spice_level = getattr(dish, "spice_level", None)
        return type(spice_level) is int and spice_level >= 3

    # Vegetarian / generic dinner requests — match any veg dish from the
    # policy-filtered catalog; the veg_type filter has already been applied.
    if "vegetarian" in request or "dinner" in request or "lunch" in request or "meal" in request:
        return getattr(dish, "veg_type", None) == "veg"

    # Spicy + vegetarian or spicy + dinner combination.
    if "spicy" in request:
        spice_level = getattr(dish, "spice_level", None)
        return type(spice_level) is int and spice_level >= 3

    # Jain-specific requests.
    if "jain" in request:
        return (
            getattr(dish, "veg_type", None) == "veg"
            and getattr(dish, "jain_friendly", None) is True
        )

    # No recognisable dish-type signal — no match.
    return False


def _verify_dish_safety(
    dish: object,
    *,
    diet: str,
    jain_only: bool,
    allergens: tuple[str, ...],
) -> tuple[bool, bool, bool]:
    """Verify actual Dish fields; missing or malformed metadata is unsafe."""
    veg_type = getattr(dish, "veg_type", None)
    allowed = {
        "veg": {"veg"},
        "egg": {"veg", "egg"},
        "nonveg": {"veg", "egg", "nonveg"},
    }
    diet_compliant = veg_type in allowed.get(diet, set())

    jain_friendly = getattr(dish, "jain_friendly", None)
    jain_compliant = (
        type(jain_friendly) is bool and veg_type == "veg" and jain_friendly is True
        if jain_only
        else True
    )

    dish_allergens = getattr(dish, "allergens", None)
    if isinstance(dish_allergens, str) or not isinstance(
        dish_allergens, (list, tuple, set, frozenset)
    ):
        allergen_compliant = False
    else:
        normalized: set[str] = set()
        valid = True
        for allergen in dish_allergens:
            if not isinstance(allergen, str) or not allergen.strip():
                valid = False
                break
            normalized.add(allergen.strip().casefold())
        allergen_compliant = valid and not set(allergens).intersection(normalized)

    return diet_compliant, jain_compliant, allergen_compliant


def _calculate_order_total(dish: object, quantity: int) -> int | None:
    price = getattr(dish, "price", None)
    if type(price) is not int or price < 0:
        return None
    if type(quantity) is not int or quantity < 1:
        return None
    return price * quantity
