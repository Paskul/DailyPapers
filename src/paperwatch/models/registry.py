"""The configured models by name, and which model runs which role.

Built once per command in paperwatch.app.context. `roles/base.py` asks it for the model of the role it runs; nothing
else picks a backend.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from paperwatch.config import DEFAULT_MODEL_NAME, ModelSettings
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.plurals import count_noun
from paperwatch.models.types import ModelBackend


@dataclass(frozen=True)
class RegisteredModel:
    name: str  # "default" for [model], otherwise the [models.<name>] table name
    settings: ModelSettings
    backend: ModelBackend

    @property
    def is_hosted(self) -> bool:
        return self.backend.capabilities().hosted

    @property
    def service_name(self) -> str:
        """The service_state row that pauses this model's work after an outage."""
        return model_service_name(self.name)


MODEL_SERVICE_NAME_PREFIX = "model:"  # service_state rows of the configured models


def model_service_name(model_name: str) -> str:
    return f"{MODEL_SERVICE_NAME_PREFIX}{model_name}"


class ModelRegistry:
    def __init__(
        self,
        models: Mapping[str, RegisteredModel],
        model_name_by_role: Mapping[str, str],
        *,
        unrouted_role_model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        """`unrouted_role_model_name` runs every role `model_name_by_role` does not name."""
        if DEFAULT_MODEL_NAME not in models or unrouted_role_model_name not in models:
            raise ConfigurationError("no default model is configured")
        unknown_model_names = sorted(set(model_name_by_role.values()) - set(models))
        if unknown_model_names:
            raise ConfigurationError(
                f"roles name {count_noun(len(unknown_model_names), 'unknown model')}: {', '.join(unknown_model_names)}"
            )
        self._models = dict(models)
        self._model_name_by_role = dict(model_name_by_role)
        self._unrouted_role_model_name = unrouted_role_model_name

    @property
    def default_model(self) -> RegisteredModel:
        return self._models[DEFAULT_MODEL_NAME]

    @property
    def models(self) -> tuple[RegisteredModel, ...]:
        """Every configured model, the default first."""
        return (self.default_model, *(model for name, model in self._models.items() if name != DEFAULT_MODEL_NAME))

    def model_named(self, model_name: str) -> RegisteredModel:
        if model_name not in self._models:
            raise ConfigurationError(f"no model named '{model_name}' is configured")
        return self._models[model_name]

    def model_for_role(self, role_name: str) -> RegisteredModel:
        """The model that runs `role_name`: its `[roles.<name>] model`, otherwise the default model."""
        return self._models[self._model_name_by_role.get(role_name, self._unrouted_role_model_name)]

    def routing_every_role_to(self, model_name: str) -> ModelRegistry:
        """The same models, with every role run by `model_name` (doctor's probe of one model)."""
        self.model_named(model_name)
        return ModelRegistry(self._models, {}, unrouted_role_model_name=model_name)
