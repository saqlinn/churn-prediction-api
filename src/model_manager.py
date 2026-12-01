from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.dataset_validator import DatasetValidationError
from src.model_registry import ModelRegistry, ModelRegistryError
from src.model_training import train_new_model


def _read_mapping(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    try:
        mapping = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read mapping JSON from '{path}'.") from exc
    if not isinstance(mapping, dict) or not all(
        isinstance(feature, str) and isinstance(column, str)
        for feature, column in mapping.items()
    ):
        raise ValueError("Mapping JSON must be an object of feature names to column names.")
    return mapping


def _print_registry(registry: ModelRegistry) -> None:
    manifest = registry.read()
    for schema_id, schema_entry in manifest["models"].items():
        active = schema_entry.get("active_version") or "(none)"
        print(f"{schema_id}: active={active}")
        for version, metadata in schema_entry.get("versions", {}).items():
            print(f"  {version}: {metadata['status']} ({metadata['artifact_path']})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train, activate, and inspect versioned customer churn models."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser(
        "train", help="Train a separate model version; training never activates it."
    )
    train_parser.add_argument("--data", type=Path, required=True, help="Labeled training CSV.")
    train_parser.add_argument(
        "--test-data",
        type=Path,
        help="Optional untouched labeled holdout CSV for final evaluation.",
    )
    train_parser.add_argument("--target-column", help="Target column when detection is ambiguous.")
    train_parser.add_argument(
        "--mapping",
        type=Path,
        help="Optional JSON object mapping canonical feature names to source columns.",
    )
    train_parser.add_argument("--version", help="Unique version name; generated if omitted.")

    activate_parser = commands.add_parser(
        "activate", help="Activate an already-registered model version."
    )
    activate_parser.add_argument("schema_id")
    activate_parser.add_argument("version")

    commands.add_parser("list", help="List registered models and active versions.")
    arguments = parser.parse_args()
    registry = ModelRegistry()
    try:
        if arguments.command == "train":
            metadata = train_new_model(
                arguments.data,
                registry=registry,
                test_path=arguments.test_data,
                target_column=arguments.target_column,
                explicit_mapping=_read_mapping(arguments.mapping),
                version=arguments.version,
            )
            print(json.dumps(metadata, indent=2, allow_nan=False))
            print(
                "\nModel version saved inactive. Activate it separately with:\n"
                f"python -m src.model_manager activate {metadata['dataset_type']} "
                f"{metadata['version']}"
            )
        elif arguments.command == "activate":
            registry.activate(arguments.schema_id, arguments.version)
            print(f"Activated {arguments.schema_id}/{arguments.version}.")
        else:
            _print_registry(registry)
    except (DatasetValidationError, ModelRegistryError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
