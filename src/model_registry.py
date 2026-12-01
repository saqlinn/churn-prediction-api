from __future__ import annotations

import json
import math
import os
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

import joblib

from src.schema_mapper import KNOWN_SCHEMAS, SchemaDefinition, build_custom_schema


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = BASE_DIR / "models"
DEFAULT_REGISTRY_PATH = DEFAULT_MODELS_DIR / "model_registry.json"
_REGISTRY_LOCK = threading.RLock()


class ModelRegistryError(RuntimeError):
    pass


class ModelRegistry:
    def __init__(
        self,
        registry_path: Path = DEFAULT_REGISTRY_PATH,
        models_dir: Path = DEFAULT_MODELS_DIR,
    ) -> None:
        self.registry_path = Path(registry_path).resolve()
        self.models_dir = Path(models_dir).resolve()
        self._default_manifest_cache: dict[str, Any] | None = None
        self._loaded_artifacts: dict[tuple[str, str], dict[str, Any]] = {}

    def _default_manifest(self) -> dict[str, Any]:
        telco_artifact = self.models_dir / "churn_model.pkl"
        if not telco_artifact.is_file():
            return {"models": {}}
        artifact = joblib.load(telco_artifact)
        schema = KNOWN_SCHEMAS["telco_churn"]
        return {
            "models": {
                schema.schema_id: {
                    "active_version": "telco-v1",
                    "versions": {
                        "telco-v1": {
                            "version": "telco-v1",
                            "dataset_type": schema.schema_id,
                            "status": "active",
                            "artifact_path": "churn_model.pkl",
                            "decision_threshold": float(artifact["churn_threshold"]),
                            "schema": _schema_to_json(schema),
                            "metrics": artifact.get("evaluation", {}),
                            "model_family": artifact.get("evaluation", {}).get(
                                "selected_model", "pretrained"
                            ),
                        }
                    },
                }
            }
        }

    def read(self) -> dict[str, Any]:
        with _REGISTRY_LOCK:
            if not self.registry_path.exists():
                if self._default_manifest_cache is None:
                    self._default_manifest_cache = self._default_manifest()
                return deepcopy(self._default_manifest_cache)
            try:
                manifest = json.loads(self.registry_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ModelRegistryError(
                    f"Unable to read model registry '{self.registry_path}'."
                ) from exc
            if not isinstance(manifest.get("models"), dict):
                raise ModelRegistryError("Model registry must contain a 'models' object.")
            return manifest

    def save(self, manifest: dict[str, Any]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.registry_path.with_suffix(
            self.registry_path.suffix + f".{os.getpid()}.tmp"
        )
        with _REGISTRY_LOCK:
            temporary_path.write_text(
                json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_path, self.registry_path)

    def get_version_metadata(self, schema_id: str, version: str) -> dict[str, Any]:
        schema_entry = self.read()["models"].get(schema_id)
        if schema_entry is None or version not in schema_entry.get("versions", {}):
            raise ModelRegistryError(
                f"Model version '{schema_id}/{version}' is not registered."
            )
        return schema_entry["versions"][version]

    def get_active_metadata(self, schema_id: str) -> dict[str, Any]:
        schema_entry = self.read()["models"].get(schema_id)
        if schema_entry is None or not schema_entry.get("active_version"):
            raise ModelRegistryError(f"No active model is registered for '{schema_id}'.")
        version = schema_entry["active_version"]
        metadata = schema_entry.get("versions", {}).get(version)
        if metadata is None or metadata.get("status") != "active":
            raise ModelRegistryError(
                f"Active model metadata is inconsistent for '{schema_id}/{version}'."
            )
        return metadata

    def load_active(self, schema_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        metadata = self.get_active_metadata(schema_id)
        cache_key = (schema_id, metadata["version"])
        artifact_path = (self.models_dir / metadata["artifact_path"]).resolve()
        if not artifact_path.is_relative_to(self.models_dir):
            raise ModelRegistryError("Registered model artifact path escapes the models directory.")
        if not artifact_path.is_file():
            raise ModelRegistryError(f"Registered model artifact is missing: {artifact_path}.")
        artifact = self._loaded_artifacts.get(cache_key)
        if artifact is None:
            artifact = joblib.load(artifact_path)
        if not isinstance(artifact, dict) or "pipeline" not in artifact:
            raise ModelRegistryError(
                f"Registered artifact '{artifact_path}' is not a supported pipeline bundle."
            )
        pipeline = artifact["pipeline"]
        if not callable(getattr(pipeline, "predict_proba", None)):
            raise ModelRegistryError(
                f"Registered artifact '{artifact_path}' does not expose probability predictions."
            )
        schema = metadata.get("schema", {})
        artifact_features = artifact.get("feature_columns")
        if artifact_features is not None and artifact_features != schema.get("feature_columns"):
            raise ModelRegistryError(
                f"Registered artifact '{artifact_path}' does not match its stored feature schema."
            )
        threshold = metadata.get("decision_threshold", artifact.get("churn_threshold"))
        if (
            not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0 <= threshold <= 1
        ):
            raise ModelRegistryError(
                f"Registered model '{schema_id}/{metadata['version']}' has an invalid decision threshold."
            )
        self._loaded_artifacts[cache_key] = artifact
        return artifact, metadata

    def active_schema_definitions(self) -> list[SchemaDefinition]:
        manifest = self.read()
        schemas: list[SchemaDefinition] = []
        for schema_id, entry in manifest["models"].items():
            version = entry.get("active_version")
            metadata = entry.get("versions", {}).get(version, {}) if version else {}
            schema_data = metadata.get("schema")
            if not schema_data:
                continue
            if schema_id in KNOWN_SCHEMAS:
                schemas.append(KNOWN_SCHEMAS[schema_id])
                continue
            schemas.append(_schema_from_json(schema_data))
        return schemas

    def all_schema_definitions(self) -> list[SchemaDefinition]:
        manifest = self.read()
        schemas = dict(KNOWN_SCHEMAS)
        for entry in manifest["models"].values():
            for metadata in entry.get("versions", {}).values():
                schema_data = metadata.get("schema")
                if schema_data:
                    schema = _schema_from_json(schema_data)
                    schemas.setdefault(schema.schema_id, schema)
        return list(schemas.values())

    def active_schema_ids(self) -> set[str]:
        manifest = self.read()
        return {
            schema_id
            for schema_id, entry in manifest["models"].items()
            if entry.get("active_version")
        }

    def register_version(self, metadata: dict[str, Any], *, activate: bool = False) -> None:
        schema_id = metadata["dataset_type"]
        version = metadata["version"]
        artifact_path = Path(metadata["artifact_path"])
        if artifact_path.is_absolute() or ".." in artifact_path.parts:
            raise ModelRegistryError("Model artifact path must be relative to the models directory.")
        resolved_artifact = (self.models_dir / artifact_path).resolve()
        if not resolved_artifact.is_relative_to(self.models_dir) or not resolved_artifact.is_file():
            raise ModelRegistryError("Model artifact must exist inside the models directory.")

        manifest = self.read()
        schema_entry = manifest["models"].setdefault(
            schema_id, {"active_version": None, "versions": {}}
        )
        if version in schema_entry["versions"]:
            raise ModelRegistryError(
                f"Model version '{schema_id}/{version}' already exists; choose a new version."
            )
        version_metadata = dict(metadata)
        version_metadata["artifact_path"] = artifact_path.as_posix()
        version_metadata["status"] = "inactive"
        schema_entry["versions"][version] = version_metadata
        if activate:
            current = schema_entry.get("active_version")
            if current:
                schema_entry["versions"][current]["status"] = "inactive"
            schema_entry["active_version"] = version
            version_metadata["status"] = "active"
        self.save(manifest)

    def activate(self, schema_id: str, version: str) -> None:
        manifest = self.read()
        schema_entry = manifest["models"].get(schema_id)
        if schema_entry is None or version not in schema_entry.get("versions", {}):
            raise ModelRegistryError(
                f"Model version '{schema_id}/{version}' is not registered."
            )
        metadata = schema_entry["versions"][version]
        artifact_path = (self.models_dir / metadata["artifact_path"]).resolve()
        if not artifact_path.is_relative_to(self.models_dir) or not artifact_path.is_file():
            raise ModelRegistryError("Cannot activate a missing or unsafe model artifact.")
        current = schema_entry.get("active_version")
        if current:
            schema_entry["versions"][current]["status"] = "inactive"
        schema_entry["active_version"] = version
        metadata["status"] = "active"
        self.save(manifest)


def _schema_to_json(schema: SchemaDefinition) -> dict[str, Any]:
    return {
        "schema_id": schema.schema_id,
        "display_name": schema.display_name,
        "feature_columns": list(schema.feature_columns),
        "numeric_features": list(schema.numeric_features),
        "categorical_features": list(schema.categorical_features),
        "feature_aliases": {
            name: list(aliases) for name, aliases in schema.feature_aliases.items()
        },
    }


def _schema_from_json(data: dict[str, Any]) -> SchemaDefinition:
    schema = build_custom_schema(
        schema_id=data["schema_id"],
        display_name=data["display_name"],
        feature_columns=tuple(data["feature_columns"]),
        numeric_features=tuple(data["numeric_features"]),
    )
    aliases = {
        name: tuple(values)
        for name, values in data.get("feature_aliases", {}).items()
    }
    return SchemaDefinition(
        schema_id=schema.schema_id,
        display_name=schema.display_name,
        feature_columns=schema.feature_columns,
        numeric_features=schema.numeric_features,
        categorical_features=schema.categorical_features,
        feature_aliases={
            name: aliases.get(name, (name,))
            for name in schema.feature_columns
        },
    )
