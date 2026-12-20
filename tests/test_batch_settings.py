"""The settings of the batch route: [batch], a model's `batch`, and a role's `batch`."""

from __future__ import annotations

import pytest
from conftest import build_in_process_app

from paperwatch.config import BATCH_AUTO, BATCH_NEVER, DEFAULT_ROLE_LIMITS
from paperwatch.core.errors import ConfigurationError


def test_the_defaults_batch_the_roles_that_can_wait_and_never_the_writer_or_the_health_check(tmp_path):
    app = build_in_process_app(tmp_path)
    assert app.config.batch.typical_duration_minutes == 60
    assert not app.config.model.batch
    assert {role: limits.batch for role, limits in app.config.role_limits.items()} == {
        role: (BATCH_NEVER if role in ("writer", "healthcheck", "abstract_triage") else BATCH_AUTO)
        for role in DEFAULT_ROLE_LIMITS
    }


@pytest.mark.parametrize(
    ("replacements", "message"),
    [
        ({"gather_seconds = 120": "gather_seconds = -1"}, "batch.gather_seconds"),
        ({"poll_interval_seconds = 300": "poll_interval_seconds = 1"}, "batch.poll_interval_seconds"),
        ({"typical_duration_minutes = 60": "typical_duration_minutes = 2000"}, "batch.typical_duration_minutes"),
        (
            {
                'model = "default"\nbatch = "never"\n\n[roles.phrase_suggester]': 'model = "default"\nbatch = "sometimes"\n\n[roles.phrase_suggester]'
            },
            "batch must be one of",
        ),
        (
            {"inference_lock_wait_seconds = 3600": "inference_lock_wait_seconds = 3600\nbatch = true"},
            "apply only to a hosted backend",
        ),
    ],
)
def test_invalid_batch_settings_are_refused(tmp_path, replacements, message):
    with pytest.raises(ConfigurationError, match=message):
        build_in_process_app(tmp_path, config_replacements=replacements)
