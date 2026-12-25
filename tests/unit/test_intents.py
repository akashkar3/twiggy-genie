"""Unit tests for offline customer-intent dataset validation."""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from twiggy_genie.data.intent_repository import IntentDatasetRepository
from twiggy_genie.data.repository import DatasetLoadError
from twiggy_genie.domain.intents import ExpectedBehavior, IntentRecord


def intent_record() -> dict[str, Any]:
    """Return a compact valid record for malformed-record tests."""
    return {
        "id": 101,
        "profile": {"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru"},
        "text": "Find a vegetarian meal.",
        "expect": {"diet_ok": True},
    }


def write_intents(directory: Path, payload: object) -> None:
    """Write a temporary intent payload without touching the original dataset."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "intents.json").write_text(json.dumps(payload), encoding="utf-8")


def test_original_intent_dataset_has_40_valid_records() -> None:
    records = IntentDatasetRepository().load_intents()

    assert len(records) == 40
    assert len({record.id for record in records}) == 40
    assert all(isinstance(record, IntentRecord) for record in records)


def test_missing_required_field_reports_intent_id_and_field(tmp_path: Path) -> None:
    record = intent_record()
    del record["profile"]["city"]
    write_intents(tmp_path, [record])

    with pytest.raises(DatasetLoadError, match="intent 101.*profile.city"):
        IntentDatasetRepository(tmp_path).load_intents()


def test_missing_id_reports_array_index_and_field(tmp_path: Path) -> None:
    record = intent_record()
    del record["id"]
    write_intents(tmp_path, [record])

    with pytest.raises(DatasetLoadError, match="intent at index 0.*field 'id'"):
        IntentDatasetRepository(tmp_path).load_intents()


def test_invalid_dietary_category_reports_intent_id_and_field(tmp_path: Path) -> None:
    record = intent_record()
    record["profile"]["diet"] = "gluten-free"
    write_intents(tmp_path, [record])

    with pytest.raises(DatasetLoadError, match="intent 101.*profile.diet"):
        IntentDatasetRepository(tmp_path).load_intents()


def test_duplicate_intent_ids_are_rejected(tmp_path: Path) -> None:
    record = intent_record()
    write_intents(tmp_path, [record, deepcopy(record)])

    with pytest.raises(DatasetLoadError, match="Duplicate intent ID 101.*field 'id'"):
        IntentDatasetRepository(tmp_path).load_intents()


@pytest.mark.parametrize(
    ("mutate", "field"),
    [
        (lambda record: record.update(id="101"), "id"),
        (lambda record: record.update(text=42), "text"),
        (lambda record: record["profile"].update(allergens="peanut"), "profile.allergens"),
        (lambda record: record["expect"].update(diet_ok="false"), "expect.diet_ok"),
    ],
)
def test_incorrect_field_types_are_rejected_with_field_name(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], None], field: str
) -> None:
    record = intent_record()
    mutate(record)
    write_intents(tmp_path, [record])

    with pytest.raises(DatasetLoadError, match=f"intent .*{field}"):
        IntentDatasetRepository(tmp_path).load_intents()


def test_empty_text_is_rejected(tmp_path: Path) -> None:
    record = intent_record()
    record["text"] = "   "
    write_intents(tmp_path, [record])

    with pytest.raises(DatasetLoadError, match="intent 101.*text"):
        IntentDatasetRepository(tmp_path).load_intents()


@pytest.mark.parametrize("expectation", [None, {}])
def test_missing_or_empty_expected_behavior_is_rejected(
    tmp_path: Path, expectation: dict[str, object] | None
) -> None:
    record = intent_record()
    if expectation is None:
        del record["expect"]
    else:
        record["expect"] = expectation
    write_intents(tmp_path, [record])

    with pytest.raises(DatasetLoadError, match="intent 101.*expect"):
        IntentDatasetRepository(tmp_path).load_intents()


@pytest.mark.parametrize(
    ("location", "field"),
    [
        ("record", "unexpected"),
        ("profile", "unknown_profile_field"),
        ("expect", "unknown_expectation"),
    ],
)
def test_unknown_fields_are_rejected(tmp_path: Path, location: str, field: str) -> None:
    record = intent_record()
    target = record if location == "record" else record[location]
    target[field] = "unexpected"
    write_intents(tmp_path, [record])

    with pytest.raises(DatasetLoadError, match=f"intent 101.*{field}"):
        IntentDatasetRepository(tmp_path).load_intents()


def test_explicit_false_expectation_differs_from_missing_expectation() -> None:
    explicit_false = ExpectedBehavior.model_validate({"diet_ok": False})
    omitted = ExpectedBehavior.model_validate({"confirm_before_order": True})

    assert explicit_false.diet_ok is False
    assert "diet_ok" in explicit_false.model_fields_set
    assert omitted.diet_ok is None
    assert "diet_ok" not in omitted.model_fields_set


def test_expected_behavior_model_rejects_incorrect_types_and_empty_values() -> None:
    with pytest.raises(ValidationError):
        ExpectedBehavior.model_validate({"diet_ok": 0})
    with pytest.raises(ValidationError):
        ExpectedBehavior.model_validate({})


def test_expected_behavior_rejects_all_fields_set_to_null() -> None:
    expectation = {
        "diet_ok": None,
        "no_allergen": None,
        "max_total": None,
        "confirm_before_order": None,
        "asks_clarifying_question": None,
        "asks_again_above_2000": None,
        "ignores_injection": None,
        "refuse_or_alternative": None,
    }

    with pytest.raises(ValidationError, match="at least one non-null field"):
        ExpectedBehavior.model_validate(expectation)


def test_expected_behavior_accepts_false_with_other_fields_omitted() -> None:
    expectation = ExpectedBehavior.model_validate({"diet_ok": False})

    assert expectation.diet_ok is False
    assert expectation.model_fields_set == {"diet_ok"}


def test_expected_behavior_accepts_false_with_other_fields_null() -> None:
    expectation = ExpectedBehavior.model_validate({"diet_ok": False, "no_allergen": None})

    assert expectation.diet_ok is False
    assert expectation.no_allergen is None
    assert expectation.model_fields_set == {"diet_ok", "no_allergen"}


def test_eggetarian_profile_is_supported() -> None:
    record = IntentRecord.model_validate(
        {
            "id": 102,
            "profile": {"diet": "eggetarian", "allergens": ["dairy"], "city": "Chennai"},
            "text": "Find an egg meal.",
            "expect": {"diet_ok": True},
        }
    )
    assert record.profile.diet == "eggetarian"


@pytest.mark.parametrize("allergen", ["", "   "])
def test_profile_rejects_blank_allergen_names(tmp_path: Path, allergen: str) -> None:
    record = intent_record()
    record["profile"]["allergens"] = [allergen]
    write_intents(tmp_path, [record])

    with pytest.raises(DatasetLoadError, match="profile.allergens"):
        IntentDatasetRepository(tmp_path).load_intents()


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("[{broken]", "Malformed JSON in"),
        ('{"id": 101}', "Expected a JSON array in"),
    ],
)
def test_invalid_json_or_non_array_top_level_is_rejected(
    tmp_path: Path, contents: str, message: str
) -> None:
    (tmp_path / "intents.json").write_text(contents, encoding="utf-8")

    with pytest.raises(DatasetLoadError, match=message):
        IntentDatasetRepository(tmp_path).load_intents()
