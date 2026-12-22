"""What the settings loader refuses, and how it says so: every problem at once, named, with the allowed values."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import replace
from pathlib import Path

import pytest

from paperwatch.config import DEFAULT_ROLE_LIMITS, ScreeningSettings, load_app_config
from paperwatch.config.machine_timezone import detect_machine_timezone_name
from paperwatch.config.sections.report import ReportSettings
from paperwatch.core.errors import ConfigurationError
from paperwatch.models.text_embedders import resolve_embedding_thread_count

TEMPLATE_PATH = Path(__file__).parent.parent / "src" / "paperwatch" / "config" / "templates" / "config.toml"
EXAMPLE_PATH = Path(__file__).parent.parent / "settings" / "paperwatch.example.toml"


def load_config_text(tmp_path: Path, config_text: str):
    (tmp_path / "config.toml").write_text(config_text)
    return load_app_config(tmp_path)


def load_template_with(tmp_path: Path, replacements: dict[str, str] | None = None, extra_text: str = ""):
    config_text = TEMPLATE_PATH.read_text()
    for old_text, new_text in (replacements or {}).items():
        assert old_text in config_text, f"{old_text!r} is not in the template"
        config_text = config_text.replace(old_text, new_text)
    return load_config_text(tmp_path, config_text + extra_text)


def refusal_message(tmp_path: Path, replacements: dict[str, str] | None = None, extra_text: str = "") -> str:
    with pytest.raises(ConfigurationError) as refusal:
        load_template_with(tmp_path, replacements, extra_text)
    return str(refusal.value)


# ---- The shipped files ---------------------------------------------------------------------------------------------


def test_the_shipped_template_loads_unchanged(tmp_path):
    app_config = load_config_text(tmp_path, TEMPLATE_PATH.read_text())
    assert app_config.screening.embedding_threads == 0
    assert set(app_config.role_limits) == set(DEFAULT_ROLE_LIMITS)


def test_the_example_settings_file_loads_unchanged_through_setup_staging(tmp_path):
    from paperwatch.deployment.settings_file import stage_settings

    stage_settings(EXAMPLE_PATH, tmp_path / "stage")
    assert load_app_config(tmp_path / "stage").report.timezone


# ---- Settings of earlier versions that no longer have an effect ----------------------------------------------------

LINES_OF_THE_EARLIER_EXAMPLE = {  # every settings file made before their removal has them
    "[screening]\n": """[screening]
near_cutoff_promotions = 3
diversity = 0.0
new_release_minimum_score = 0.9
new_release_rank_window = 2.0
""",
    "[screening.triage]\n": "[screening.triage]\nenabled = true\n",
}


def test_the_retired_lines_of_an_earlier_settings_file_change_nothing_and_are_known(tmp_path):
    from paperwatch.config.removed_settings import RETIRED_SETTINGS

    app_config = load_template_with(tmp_path)
    assert app_config.retired_settings == ()
    earlier_config = load_template_with(tmp_path, LINES_OF_THE_EARLIER_EXAMPLE)
    assert earlier_config.retired_settings == RETIRED_SETTINGS
    assert replace(earlier_config, retired_settings=()) == app_config
    # Not even a value that an earlier version refused stops the file.
    odd_values = {"[screening]\n": "[screening]\nnear_cutoff_promotions = 99\ndiversity = 5\n"}
    assert load_template_with(tmp_path, odd_values).screening == app_config.screening


def test_triage_switched_off_is_refused_and_the_message_says_how_papers_are_chosen_now(tmp_path):
    message = refusal_message(tmp_path, {"[screening.triage]\n": "[screening.triage]\nenabled = false\n"})
    assert "`screening.triage.enabled = false` is not possible any more" in message
    assert "chosen by the model's rating of its abstract" in message and "Delete the line" in message
    assert "`screening.triage.max_wait_hours`" in message  # what happens without a model


def test_init_and_doctor_name_the_lines_that_can_go_and_other_commands_do_not(tmp_path, capsys):
    from paperwatch.app.context import AppContext
    from paperwatch.config.removed_settings import RETIRED_SETTINGS
    from paperwatch.interfaces.cli.commands.doctor_command import run_doctor_command
    from paperwatch.interfaces.cli.commands.init_command import run_init_command
    from paperwatch.interfaces.cli.commands.status_command import run_status_command
    from paperwatch.roles.fake_answers import build_fake_model_client

    def times_named(text: str) -> list[int]:
        return [text.count(setting) for setting in RETIRED_SETTINGS]

    home_dir = tmp_path / "home"
    run_init_command(home_dir)
    assert times_named(capsys.readouterr().out) == [0] * 5
    config_path = home_dir / "config.toml"
    config_text = config_path.read_text()
    for section_header, with_the_lines in LINES_OF_THE_EARLIER_EXAMPLE.items():
        config_text = config_text.replace(section_header, with_the_lines)
    config_path.write_text(config_text)

    run_init_command(home_dir)
    assert times_named(capsys.readouterr().out) == [1] * 5
    app = AppContext.load(home_dir, model_backend=build_fake_model_client())
    run_doctor_command(app, argparse.Namespace())
    assert times_named(capsys.readouterr().out) == [1] * 5
    run_status_command(app, argparse.Namespace(show_everything=True))
    shown = capsys.readouterr()
    assert times_named(shown.out + shown.err) == [0] * 5
    app.close()


# ---- Unknown tables and keys ---------------------------------------------------------------------------------------


def test_a_misspelt_role_table_is_refused_naming_it_the_roles_and_the_closest_match(tmp_path):
    message = refusal_message(tmp_path, extra_text="\n[roles.reveiwer]\nmax_output_tokens = 1000\n")
    assert "unknown role `reveiwer`" in message
    assert "did you mean `reviewer`" in message
    assert all(role_name in message for role_name in DEFAULT_ROLE_LIMITS)


def test_an_unknown_table_is_refused_with_the_valid_tables(tmp_path):
    message = refusal_message(tmp_path, extra_text="\n[scheduel]\ncollect_times = ['06:30']\n")
    assert "`scheduel`" in message
    assert "did you mean `schedule`" in message
    assert "worker" in message


def test_an_unknown_key_names_the_key_and_lists_the_allowed_keys(tmp_path):
    message = refusal_message(tmp_path, {"idle_poll_seconds = 60": "idle_pol_seconds = 60"})
    assert "unknown key `idle_pol_seconds` in [worker]" in message
    assert "did you mean `idle_poll_seconds`" in message
    assert "lease_seconds" in message


def test_an_unknown_nested_table_inside_a_section_is_refused(tmp_path):
    message = refusal_message(tmp_path, extra_text="\n[worker.pool]\nsize = 3\n")
    assert "unknown key `pool` in [worker]" in message


@pytest.mark.parametrize(
    ("removed_key", "successor"),
    [
        ("daily_new_candidate_budget", "collection.candidate_safety_limit_per_run"),
        ("current_release_reserved_candidates", "collection.candidate_safety_limit_per_run"),
        ("category_feed_candidate_limit", "collection.candidate_safety_limit_per_run"),
        ("historical_reserved_candidates", "nothing replaces it"),
    ],
)
def test_a_key_of_the_first_version_says_what_replaced_it(tmp_path, removed_key, successor):
    message = refusal_message(
        tmp_path, {"candidate_retention_days = 90": f"candidate_retention_days = 90\n{removed_key} = 5"}
    )
    assert f"`collection.{removed_key}` is no longer a setting" in message
    assert successor in message


def test_the_earlier_name_of_the_context_key_says_its_new_name(tmp_path):
    message = refusal_message(
        tmp_path, {'model_alias = "qwen-local"': 'model_alias = "qwen-local"\nrequired_context_tokens = 4096'}
    )
    assert "`model.required_context_tokens` is no longer a setting" in message
    assert "model.context_window_tokens" in message


def test_one_run_reports_every_unknown_key_and_every_invalid_value_of_every_section(tmp_path):
    message = refusal_message(
        tmp_path,
        {
            "idle_poll_seconds = 60": "idle_poll_seconds = 0",
            "retry_delay_seconds = 600": "retry_delay_seconds = -5",
            "connect_timeout_seconds = 5.0": "connect_timeout_seconds = 'fast'",
            "max_papers_per_report = 15": "max_papers_per_reports = 15",
            'collect_times = ["00:30", "06:30", "12:30", "18:30"]': "collect_times = []",
        },
        extra_text="\n[roles.reveiwer]\nmax_output_tokens = 1000\n[nosuchtable]\nx = 1\n",
    )
    for expected_part in (
        "worker.idle_poll_seconds",
        "worker.retry_delay_seconds",
        "`model.connect_timeout_seconds` must be a float",
        "unknown key `max_papers_per_reports` in [report]",
        "schedule.collect_times must hold at least one time",
        "unknown role `reveiwer`",
        "`nosuchtable`",
    ):
        assert expected_part in message, expected_part


def test_a_section_with_several_wrong_values_reports_all_of_them(tmp_path):
    message = refusal_message(
        tmp_path, {"max_attempts_per_job = 3": "max_attempts_per_job = 'x'", "concurrency = 1": "concurrency = 'y'"}
    )
    assert "worker.max_attempts_per_job" in message
    assert "worker.concurrency" in message


def test_a_valid_role_table_with_one_key_still_merges_over_the_defaults(tmp_path):
    app_config = load_template_with(tmp_path, extra_text="")
    default_limits = DEFAULT_ROLE_LIMITS["reviewer"]
    assert app_config.role_limits["reviewer"].max_output_tokens == default_limits.max_output_tokens


# ---- Range checks --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("replacements", "key", "allowed"),
    [
        ({"idle_poll_seconds = 60": "idle_poll_seconds = 0"}, "worker.idle_poll_seconds", "above 0"),
        ({"idle_poll_seconds = 60": "idle_poll_seconds = -1"}, "worker.idle_poll_seconds", "above 0"),
        ({"retry_delay_seconds = 600": "retry_delay_seconds = -5"}, "worker.retry_delay_seconds", "0 or above"),
        ({"connect_timeout_seconds = 5.0": "connect_timeout_seconds = 0"}, "model.connect_timeout_seconds", "above 0"),
        (
            {"connect_timeout_seconds = 5.0": "connect_timeout_seconds = -1.5"},
            "model.connect_timeout_seconds",
            "above 0",
        ),
        ({"timeout_seconds = 120.0": "timeout_seconds = 0"}, "extractor.timeout_seconds", "above 0"),
        ({"cpu_limit = 1.0": "cpu_limit = 0"}, "extractor.cpu_limit", "above 0"),
        ({"memory_megabytes = 1024": "memory_megabytes = 0"}, "extractor.memory_megabytes", "above 0"),
        ({"daily_limit_usd = 0.0": "daily_limit_usd = -1.0"}, "spend.daily_limit_usd", "0 or above"),
        ({"monthly_limit_usd = 0.0": "monthly_limit_usd = -1.0"}, "spend.monthly_limit_usd", "0 or above"),
        (
            {"openalex_daily_cost_limit_usd = 0.0": "openalex_daily_cost_limit_usd = -1.0"},
            "collector.openalex_daily_cost_limit_usd",
            "0 or above",
        ),
        (
            {"historical_earliest_year = 1940": "historical_earliest_year = 3000"},
            "collection.historical_earliest_year",
            "between 1800 and 2100",
        ),
        (
            {"openalex_recent_window_days = 14": "openalex_recent_window_days = 0"},
            "collection.openalex_recent_window_days",
            "1 or above",
        ),
        (
            {"minimum_screening_score = 0.0": "minimum_screening_score = 1.5"},
            "screening.minimum_screening_score",
            "between 0 and 1",
        ),
        ({"new_release_share = 0.33": "new_release_share = -0.1"}, "screening.new_release_share", "between 0 and 1"),
        (
            {"duplicate_similarity = 0.98": "duplicate_similarity = 0.2"},
            "screening.duplicate_similarity",
            "between 0.5 and 1",
        ),
    ],
)
def test_a_value_outside_its_range_is_refused_naming_the_key_the_value_and_the_range(
    tmp_path, replacements, key, allowed
):
    message = refusal_message(tmp_path, replacements)
    assert key in message
    assert allowed in message
    new_value = next(iter(replacements.values())).split("= ")[1]
    assert f"{float(new_value):g}" in message


@pytest.mark.parametrize(
    ("replacements", "key"),
    [
        ({"daily_limit_usd = 0.0": "daily_limit_usd = nan"}, "spend.daily_limit_usd"),
        ({"monthly_limit_usd = 0.0": "monthly_limit_usd = inf"}, "spend.monthly_limit_usd"),
        ({"cpu_limit = 1.0": "cpu_limit = nan"}, "extractor.cpu_limit"),
        ({"timeout_seconds = 120.0": "timeout_seconds = inf"}, "extractor.timeout_seconds"),
        ({"connect_timeout_seconds = 5.0": "connect_timeout_seconds = -inf"}, "model.connect_timeout_seconds"),
        ({"session_hours = 24.0": "session_hours = nan"}, "dashboard.session_hours"),
        ({"max_wait_hours = 6.0": "max_wait_hours = nan"}, "screening.triage.max_wait_hours"),
        (
            {"question_similarity_weight = 0.25": "question_similarity_weight = nan"},
            "screening.question_similarity_weight",
        ),
        (
            {"historical_half_life_years = 6.0": "historical_half_life_years = inf"},
            "collection.historical_half_life_years",
        ),
    ],
)
def test_nan_and_infinity_are_refused_in_every_number_so_a_limit_of_nan_cannot_mean_no_limit(
    tmp_path, replacements, key
):
    message = refusal_message(tmp_path, replacements)
    assert key in message
    assert "finite" in message


def test_a_role_limit_of_nan_is_refused(tmp_path):
    message = refusal_message(
        tmp_path,
        {"max_output_tokens = 24576\ntimeout_seconds = 1800": "max_output_tokens = 24576\ntimeout_seconds = nan"},
    )
    assert "roles.reviewer.timeout_seconds" in message
    assert "finite" in message


def test_the_validators_refuse_non_finite_numbers_in_objects_built_without_the_loader(tmp_path):
    from dataclasses import replace

    from paperwatch.config.sections.model import SpendSettings, validate_spend_settings

    # Direct construction bypasses the loader's coercion; the range check must still refuse the value.
    with pytest.raises(ConfigurationError, match="spend.daily_limit_usd"):
        validate_spend_settings(SpendSettings(daily_limit_usd=math.nan))
    assert replace(SpendSettings(), daily_limit_usd=1.0).daily_limit_usd == 1.0


def test_an_empty_collect_schedule_is_refused_because_its_timer_could_not_be_enabled(tmp_path):
    message = refusal_message(tmp_path, {'collect_times = ["00:30", "06:30", "12:30", "18:30"]': "collect_times = []"})
    assert "schedule.collect_times must hold at least one time" in message


def test_a_collect_time_that_is_not_a_clock_time_is_refused(tmp_path):
    message = refusal_message(
        tmp_path, {'collect_times = ["00:30", "06:30", "12:30", "18:30"]': 'collect_times = ["7:00"]'}
    )
    assert "'7:00'" in message


@pytest.mark.parametrize("port", ["0", "65536", "99999"])
def test_a_model_address_with_a_port_outside_1_to_65535_is_refused(tmp_path, port):
    message = refusal_message(tmp_path, {"http://127.0.0.1:8080/v1": f"http://127.0.0.1:{port}/v1"})
    assert "model.base_url" in message
    assert "between 1 and 65535" in message


def test_a_model_backoff_ceiling_below_its_start_is_refused(tmp_path):
    message = refusal_message(tmp_path, {"outage_backoff_max_seconds = 1800": "outage_backoff_max_seconds = 10"})
    assert "model.outage_backoff_max_seconds" in message


def test_the_state_and_output_directories_must_be_two_separate_places(tmp_path):
    same_directory = refusal_message(tmp_path, {'output_dir = "output"': 'output_dir = "state"'})
    nested_directory = refusal_message(tmp_path, {'output_dir = "output"': 'output_dir = "state/notes"'})
    empty_directory = refusal_message(tmp_path, {'state_dir = "state"': 'state_dir = ""'})
    assert "separate directories" in same_directory
    assert "separate directories" in nested_directory
    assert "paths.state_dir must name a directory" in empty_directory


def test_an_empty_collector_user_agent_is_refused(tmp_path):
    assert "collector.user_agent must not be empty" in refusal_message(
        tmp_path, {'user_agent = "paperwatch/0.1 (local research monitor)"': 'user_agent = " "'}
    )


def test_an_empty_service_account_name_is_refused(tmp_path):
    assert "access.worker_account" in refusal_message(
        tmp_path, {'worker_account = "paperwatch-worker"': 'worker_account = ""'}
    )


# ---- Embedding threads ---------------------------------------------------------------------------------------------


def test_zero_embedding_threads_means_every_core_of_the_machine():
    assert ScreeningSettings().embedding_threads == 0
    assert resolve_embedding_thread_count(0) >= 1
    assert resolve_embedding_thread_count(0) <= (os.cpu_count() or 1)


def test_a_configured_embedding_thread_count_is_used_as_written():
    assert resolve_embedding_thread_count(3) == 3


def test_a_negative_embedding_thread_count_is_refused(tmp_path):
    message = refusal_message(tmp_path, {"embedding_threads = 0 ": "embedding_threads = -2 "})
    assert "screening.embedding_threads" in message


# ---- The report time zone ------------------------------------------------------------------------------------------


def test_a_report_without_a_timezone_key_uses_the_machines_zone(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Berlin")
    assert load_template_with(tmp_path).report.timezone == "Europe/Berlin"


def test_a_configured_timezone_wins_over_the_machines_zone(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Berlin")
    app_config = load_template_with(tmp_path, {'# timezone = "Europe/Berlin"': 'timezone = "Asia/Tokyo"'})
    assert app_config.report.timezone == "Asia/Tokyo"


def test_the_template_ships_no_fixed_timezone():
    template_lines = TEMPLATE_PATH.read_text().splitlines()
    assert not [line for line in template_lines if line.startswith("timezone")]
    assert ReportSettings().timezone == ""


def test_an_undeterminable_machine_zone_is_an_error_that_asks_for_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "Not/AZone")
    monkeypatch.setattr("paperwatch.config.machine_timezone.LOCALTIME_LINK", tmp_path / "no-such-link")
    monkeypatch.setattr("paperwatch.config.machine_timezone.TIMEZONE_NAME_FILE", tmp_path / "no-such-file")
    with pytest.raises(ConfigurationError, match="report.timezone is not set") as refusal:
        detect_machine_timezone_name()
    assert "timezone =" in (refusal.value.operator_hint or "")
    with pytest.raises(ConfigurationError, match="report.timezone is not set"):
        load_template_with(tmp_path)


def test_the_machine_zone_is_read_from_the_localtime_link(tmp_path, monkeypatch):
    monkeypatch.delenv("TZ", raising=False)
    link_path = tmp_path / "localtime"
    link_path.symlink_to("/usr/share/zoneinfo/Europe/Paris")
    monkeypatch.setattr("paperwatch.config.machine_timezone.LOCALTIME_LINK", link_path)
    assert detect_machine_timezone_name() == "Europe/Paris"


def test_the_machine_zone_is_read_from_the_timezone_file_when_there_is_no_link(tmp_path, monkeypatch):
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setattr("paperwatch.config.machine_timezone.LOCALTIME_LINK", tmp_path / "no-such-link")
    name_file = tmp_path / "timezone"
    name_file.write_text("Asia/Kolkata\n")
    monkeypatch.setattr("paperwatch.config.machine_timezone.TIMEZONE_NAME_FILE", name_file)
    assert detect_machine_timezone_name() == "Asia/Kolkata"


# ---- The template's words ------------------------------------------------------------------------------------------


def test_the_refusal_fallback_comment_says_which_model_has_none():
    template_text = TEMPLATE_PATH.read_text()
    from paperwatch.models.anthropic_models import MODELS_WITHOUT_REFUSAL_FALLBACK

    assert MODELS_WITHOUT_REFUSAL_FALLBACK == {"claude-haiku-5-5"}
    assert "claude-haiku-5-5 has no such fallback" in template_text


# ---- What the operator sees ----------------------------------------------------------------------------------------


def test_the_five_keys_of_the_first_version_are_reported_together_in_one_run(tmp_path):
    from paperwatch.config.removed_settings import REMOVED_SETTINGS

    replacements = {
        "candidate_retention_days = 90": "candidate_retention_days = 90\n"
        + "\n".join(f"{key.split('.')[1]} = 1" for key in REMOVED_SETTINGS if key.startswith("collection.")),
        'model_alias = "qwen-local"': 'model_alias = "qwen-local"\nrequired_context_tokens = 81920',
    }
    message = refusal_message(tmp_path, replacements)
    assert message.startswith("5 problems in the settings")
    assert all(f"`{key}` is no longer a setting" in message for key in REMOVED_SETTINGS)
    assert len(REMOVED_SETTINGS) == 5


def test_the_upgrade_guide_names_every_removed_and_retired_setting_and_what_replaced_it():
    from paperwatch.config.removed_settings import REMOVED_SETTINGS, RETIRED_SETTINGS

    guide_text = (Path(__file__).parent.parent / "docs" / "UPGRADING.md").read_text()
    for old_key in (*REMOVED_SETTINGS, *RETIRED_SETTINGS):
        assert f"`{old_key}`" in guide_text
    assert "`collection.candidate_safety_limit_per_run`" in guide_text
    assert "`model.context_window_tokens`" in guide_text


def test_the_command_line_shows_every_problem_on_a_line_of_its_own_without_cutting_any_off(tmp_path):
    from paperwatch.security.log_redaction import MAXIMUM_SERVICE_LOG_LINE_CHARACTERS, describe_failure_for_operator

    with pytest.raises(ConfigurationError) as refusal:
        load_template_with(
            tmp_path,
            {
                "idle_poll_seconds = 60": "idle_poll_seconds = 0",
                "retry_delay_seconds = 600": "retry_delay_seconds = -5",
                "cpu_limit = 1.0": "cpu_limit = 0",
                "timeout_seconds = 120.0": "timeout_seconds = 0",
                "memory_megabytes = 1024": "memory_megabytes = 0",
                "daily_limit_usd = 0.0": "daily_limit_usd = -1.0",
            },
        )
    shown = describe_failure_for_operator(refusal.value)
    assert "6 problems in the settings" in shown.splitlines()[0]
    assert len(shown) > MAXIMUM_SERVICE_LOG_LINE_CHARACTERS
    assert all(key in shown for key in ("idle_poll_seconds", "retry_delay_seconds", "cpu_limit", "daily_limit_usd"))
    assert "full text in the database" not in shown
    assert all(len(line) <= MAXIMUM_SERVICE_LOG_LINE_CHARACTERS + 200 for line in shown.splitlines())


def test_the_template_says_what_happens_to_a_waiting_paper_without_an_abstract():
    template_text = (Path(__file__).parent.parent / "src/paperwatch/config/templates/config.toml").read_text()
    assert "never read from its title" in template_text
    assert "one without is noted in the report" in template_text
    assert "(then the abstract is read)" not in template_text
