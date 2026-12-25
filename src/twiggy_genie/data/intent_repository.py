"""Load and validate the local offline intent evaluation dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from twiggy_genie.data.repository import DatasetLoadError
from twiggy_genie.domain.intents import IntentRecord

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "twiggy_genie_v1"


class IntentDatasetRepository:
    """Load validated intent records from ``intents.json``.

    Args:
        data_dir: Directory containing ``intents.json``. Defaults to the
            repository's existing ``twiggy_genie_v1`` folder.
    """

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR

    def load_intents(self) -> list[IntentRecord]:
        """Read, validate, and return all intent records in file order."""
        path = self.data_dir / "intents.json"
        try:
            with path.open("r", encoding="utf-8") as dataset_file:
                payload: Any = json.load(dataset_file)
        except FileNotFoundError as exc:
            raise DatasetLoadError(f"Dataset file not found: {path}") from exc
        except json.JSONDecodeError as exc:
            raise DatasetLoadError(
                f"Malformed JSON in {path} at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            ) from exc
        except OSError as exc:
            raise DatasetLoadError(f"Could not read dataset file {path}: {exc}") from exc

        if not isinstance(payload, list):
            raise DatasetLoadError(f"Expected a JSON array in {path}")

        records: list[IntentRecord] = []
        id_indices: dict[int, int] = {}
        for index, raw_record in enumerate(payload):
            try:
                record = IntentRecord.model_validate(raw_record)
            except ValidationError as exc:
                raw_id = raw_record.get("id") if isinstance(raw_record, dict) else None
                label = f"intent {raw_id!r}" if raw_id is not None else f"intent at index {index}"
                details = "; ".join(
                    f"field '{'.'.join(str(part) for part in error['loc']) or '<record>'}': "
                    f"{error['msg']}"
                    for error in exc.errors(include_url=False)
                )
                raise DatasetLoadError(f"Invalid {label} in {path}: {details}") from exc

            if record.id in id_indices:
                first_index = id_indices[record.id]
                raise DatasetLoadError(
                    f"Duplicate intent ID {record.id} in {path} at indices "
                    f"{first_index} and {index} (field 'id')"
                )
            id_indices[record.id] = index
            records.append(record)

        return records
