"""What a stage that calls a model needs from the running command: the model-call settings, the database, and the
model registry (which model runs which role). Any other settings a stage needs are separate arguments.

paperwatch.app.context.AppContext satisfies it; stages depend on this protocol, not on the app layer.
"""

from __future__ import annotations

import sqlite3
from typing import Protocol

from paperwatch.models.registry import ModelRegistry
from paperwatch.roles.base import ModelCallSettings


class ModelWorkContext(Protocol):
    @property
    def model_call_settings(self) -> ModelCallSettings: ...

    @property
    def connection(self) -> sqlite3.Connection: ...

    @property
    def model_registry(self) -> ModelRegistry: ...
