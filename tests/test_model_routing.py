"""Named models, the hosted-model privacy switch, spend limits, per-model concurrency, capability-driven reading
plans, the model-call migration, and the egress policy of commands that use a model. No test reaches a real model
or a hosted service."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest
from conftest import build_in_process_app

from paperwatch.app.context import build_model_registry, reading_capacity
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.config import ModelSettings, SpendSettings
from paperwatch.core.clock import format_utc_timestamp, parse_utc_timestamp, utc_now
from paperwatch.core.errors import ConfigurationError, SpendLimitReached
from paperwatch.interfaces.cli.main import select_egress_policy_for_command
from paperwatch.models.inference_gate import inference_slot_paths, waits_for_report_reservation
from paperwatch.models.registry import ModelRegistry, RegisteredModel
from paperwatch.models.spend_limits import refuse_hosted_call_over_spend_limit, spend_periods_at
from paperwatch.models.types import ModelCapabilities, ModelPrice, TokenUsage
from paperwatch.pipeline.fulltext.passages import Passage, SectionKind
from paperwatch.pipeline.reading.reading_plan import ReadingCapacity, passage_characters_that_fit
from paperwatch.roles.base import run_role_once
from paperwatch.roles.fake_answers import build_fake_model_client
from paperwatch.roles.healthcheck import HEALTHCHECK_EXPECTED_FINAL_ANSWER, HEALTHCHECK_ROLE
from paperwatch.security.egress_guard import ANTHROPIC_API_NETWORKS, build_model_policy
from paperwatch.security.log_redaction import redact_service_log_text
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.model_calls import sum_hosted_cost_usd
from paperwatch.storage.promotions import promote_paper_directly_and_queue_review

HOSTED_PRICE = ModelPrice(
    input_usd_per_mtok=2.0, output_usd_per_mtok=10.0, cache_read_usd_per_mtok=0.1, cache_write_usd_per_mtok=2.5
)
HOSTED_CAPABILITIES = ModelCapabilities(
    context_window_tokens=1_000_000,
    max_output_tokens=128_000,
    max_concurrent_requests=3,
    reasoning_levels=("low", "medium", "high"),
    hosted=True,
    price=HOSTED_PRICE,
)
SPEND_LIMIT_LINES = {
    "daily_limit_usd = 0.0": "daily_limit_usd = 1.0",
    "monthly_limit_usd = 0.0": "monthly_limit_usd = 5.0",
}
HOSTED_MODEL_TABLE = """
[models.hosted]
backend = "anthropic"
model = "claude-sonnet-5-5"
api_key_file = "secrets/key"
"""


def hosted_registry(app, *, usage: TokenUsage) -> ModelRegistry:
    """Every role on a fake that poses as a priced hosted model."""
    fake_hosted = build_fake_model_client(
        {HEALTHCHECK_ROLE.role_name: HEALTHCHECK_EXPECTED_FINAL_ANSWER},
        capabilities=HOSTED_CAPABILITIES,
        usage_per_call=usage,
    )
    return ModelRegistry(
        {"default": RegisteredModel("default", ModelSettings(backend="fake"), fake_hosted)},
        {},
    )


# --------------------------------------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------------------------------------


def test_hosted_models_are_off_by_default_and_a_hosted_table_is_refused_without_the_switch(tmp_path):
    app = build_in_process_app(tmp_path / "ok")
    assert not app.config.privacy.allow_hosted_models and not app.config.hosted_models_enabled
    assert (app.config.spend.daily_limit_usd, app.config.spend.monthly_limit_usd) == (0.0, 0.0)
    app.close()
    with pytest.raises(ConfigurationError, match="hosted models are not allowed"):
        build_in_process_app(
            tmp_path / "refused",
            config_replacements={"[privacy]\nallow": HOSTED_MODEL_TABLE + "[privacy]\nallow"},
        )


def test_a_role_naming_an_unknown_model_is_refused_at_load(tmp_path):
    writer_lines = 'reasoning_effort = "medium"               # also bounded by report.writer_deadline_minutes\n'
    with pytest.raises(ConfigurationError, match="names no configured model"):
        build_in_process_app(
            tmp_path / "home",
            config_replacements={writer_lines + 'model = "default"': writer_lines + 'model = "elsewhere"'},
        )


@pytest.mark.parametrize(
    "key_line",
    ['api_key = "anything"', 'alias_note = "sk-ant-api03-abcdefghijklmnop"'],
)
def test_an_api_key_in_config_toml_is_refused_and_not_echoed(tmp_path, key_line):
    with pytest.raises(ConfigurationError, match="keys never go into config.toml") as raised:
        build_in_process_app(
            tmp_path / "home",
            config_replacements={'model_alias = "qwen-local"': f'model_alias = "qwen-local"\n{key_line}'},
        )
    assert "sk-ant-api03" not in str(raised.value)


def test_an_anthropic_key_is_redacted_from_service_logs():
    redacted = redact_service_log_text("request failed for key sk-ant-api03-abcdefghijklmnop_qr in header")
    assert "sk-ant-" not in redacted and "request failed" in redacted


def test_a_role_output_limit_above_its_models_limit_is_refused_when_the_registry_is_built(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    small = ModelCapabilities(
        context_window_tokens=8192, max_output_tokens=4096, max_concurrent_requests=1, reasoning_levels=(), hosted=False
    )
    with pytest.raises(ConfigurationError, match="exceeds the output limit 4096"):
        build_model_registry(app.config, replacement_backend=build_fake_model_client(capabilities=small))
    app.close()


# --------------------------------------------------------------------------------------------------------------------
# Spend limits
# --------------------------------------------------------------------------------------------------------------------


def test_spend_periods_follow_the_report_timezone():
    new_york = ZoneInfo("America/New_York")
    periods = spend_periods_at(datetime(2026, 12, 1, 3, 0, tzinfo=UTC), new_york)  # still 30 November in New York
    assert periods.day_start == datetime(2026, 11, 30, tzinfo=new_york)
    assert periods.next_day_start == datetime(2026, 12, 1, tzinfo=new_york)
    assert (periods.month_start, periods.next_month_start) == (
        datetime(2026, 11, 1, tzinfo=new_york),
        datetime(2026, 12, 1, tzinfo=new_york),
    )


def test_hosted_calls_are_priced_and_refused_once_the_daily_limit_is_reached(tmp_path):
    app = build_in_process_app(tmp_path / "home", config_replacements=SPEND_LIMIT_LINES)
    # 100k input tokens at $2 and 50k output at $10 per MTok: $0.70 per call.
    app.model_registry = hosted_registry(app, usage=TokenUsage(input_tokens=100_000, output_tokens=50_000))

    def call() -> None:
        run_role_once(
            role_definition=HEALTHCHECK_ROLE,
            role_input={},
            model_call_settings=app.model_call_settings,
            model_registry=app.model_registry,
            connection=app.connection,
        )

    call()
    call()  # $0.70 < $1.00 when it starts: allowed, and the day ends at $1.40
    [cost, hosted] = app.connection.execute("SELECT cost_usd, hosted FROM model_calls LIMIT 1").fetchone()
    assert (cost, hosted) == (pytest.approx(0.70), 1)
    requests_before = len(app.model_backend.received_requests)
    with pytest.raises(SpendLimitReached, match="daily_limit_usd") as raised:
        call()
    assert len(app.model_backend.received_requests) == requests_before  # nothing was sent
    assert app.connection.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0] == 2  # nor logged as a call
    periods = spend_periods_at(utc_now(), ZoneInfo(app.config.report.timezone))
    assert raised.value.resumes_at == periods.next_day_start
    assert raised.value.failed_component == "model" and not raised.value.is_service_outage
    app.close()


def test_the_monthly_limit_counts_every_day_of_the_month(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    timezone = ZoneInfo("UTC")
    moment = datetime(2026, 12, 18, 12, tzinfo=UTC)
    for day, cost in ((2, 3.0), (10, 2.5), (18, 0.1)):
        app.connection.execute(
            "INSERT INTO model_calls (call_id, role_name, prompt_version, started_at, duration_seconds, outcome, "
            "hosted, cost_usd) VALUES (?, 'reviewer', 'v', ?, 1, 'ok', 1, ?)",
            (f"c{day}", format_utc_timestamp(datetime(2026, 12, day, 9, tzinfo=UTC)), cost),
        )
    app.connection.execute(  # a local call never counts
        "INSERT INTO model_calls (call_id, role_name, prompt_version, started_at, duration_seconds, outcome, hosted, "
        "cost_usd) VALUES ('local', 'reviewer', 'v', ?, 1, 'ok', 0, 50.0)",
        (format_utc_timestamp(moment),),
    )
    month = spend_periods_at(moment, timezone)
    assert sum_hosted_cost_usd(app.connection, month.month_start, month.next_month_start) == pytest.approx(5.6)
    with pytest.raises(SpendLimitReached, match="monthly_limit_usd") as raised:
        refuse_hosted_call_over_spend_limit(
            app.connection, SpendSettings(daily_limit_usd=1.0, monthly_limit_usd=5.0), timezone, moment, "reviewer"
        )
    assert raised.value.resumes_at == datetime(2027, 1, 1, tzinfo=timezone)
    app.close()


def _queue_one_reading(app) -> None:
    from conftest import RECORDED_PAPER_FIXTURE

    from paperwatch.providers.fixture_source import RecordedFixtureSource

    [record] = RecordedFixtureSource(RECORDED_PAPER_FIXTURE).fetch_records()
    promote_paper_directly_and_queue_review(
        app.connection, record_collected_paper(app.connection, record).paper_id, max_attempts=3
    )


def test_a_job_that_meets_the_spend_limit_is_held_until_the_period_rolls_over(tmp_path):
    app = build_in_process_app(tmp_path / "home")  # [spend] limits are 0: no hosted spending at all
    app.model_registry = hosted_registry(app, usage=TokenUsage(input_tokens=1, output_tokens=1))
    _queue_one_reading(app)
    cycle_report = run_single_work_cycle(app, probe_paused_model_now=False)
    assert cycle_report.outcome == WorkCycleOutcome.JOB_RELEASED_UNCHARGED, cycle_report.message
    [job] = app.connection.execute("SELECT status, attempts, due_at, last_error_component FROM jobs").fetchall()
    assert (job["status"], job["attempts"], job["last_error_component"]) == ("queued", 0, "model")
    periods = spend_periods_at(utc_now(), ZoneInfo(app.config.report.timezone))
    # A limit of 0 is reached by the month as well: the job waits for the next month.
    assert parse_utc_timestamp(job["due_at"]) == periods.next_month_start
    assert app.model_backend.received_requests == []
    app.close()


# --------------------------------------------------------------------------------------------------------------------
# Per-model concurrency
# --------------------------------------------------------------------------------------------------------------------


def test_each_model_has_its_own_inference_slots(tmp_path):
    lock_path = tmp_path / "state" / "inference.lock"
    local_default = RegisteredModel("default", ModelSettings(), build_fake_model_client())
    local_other = RegisteredModel("small", ModelSettings(), build_fake_model_client())
    hosted = RegisteredModel("hosted", ModelSettings(), build_fake_model_client(capabilities=HOSTED_CAPABILITIES))
    assert inference_slot_paths(local_default, lock_path) == (lock_path,)
    assert inference_slot_paths(local_other, lock_path) == (tmp_path / "state" / "inference-small.lock",)
    assert [path.name for path in inference_slot_paths(hosted, lock_path)] == [
        "inference-hosted-1.lock",
        "inference-hosted-2.lock",
        "inference-hosted-3.lock",
    ]
    # Only a call on the writer's own local model yields to the report's reservation.
    assert waits_for_report_reservation(local_default, local_default)
    assert not waits_for_report_reservation(local_other, local_default)
    assert not waits_for_report_reservation(hosted, hosted)


def passages_of_sections(*, section_count: int, characters_per_section: int) -> tuple[Passage, ...]:
    """Method sections of 1000-character passages."""
    passages: list[Passage] = []
    for section_number in range(1, section_count + 1):
        for passage_number in range(characters_per_section // 1000):
            passages.append(
                Passage(
                    f"P{len(passages) + 1}",
                    section_number,
                    f"{section_number} Method part {section_number}",
                    SectionKind.METHOD,
                    f"Passage {passage_number} of section {section_number}. " + "x" * 950,
                )
            )
    return tuple(passages)


# --------------------------------------------------------------------------------------------------------------------
# Reading plans sized by the models
# --------------------------------------------------------------------------------------------------------------------


def test_reading_capacity_follows_the_reading_models(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    local_capacity = reading_capacity(app.config, app.model_registry)
    # A local reviewer keeps the one-section rule unless reading.single_pass_max_characters says otherwise.
    assert local_capacity.single_pass_characters == app.config.reading.section_max_characters
    app.model_registry = hosted_registry(app, usage=TokenUsage())
    hosted_capacity = reading_capacity(app.config, app.model_registry)
    reviewer_output = app.config.role_limits["reviewer"].max_output_tokens
    assert hosted_capacity.single_pass_characters == passage_characters_that_fit(1_000_000, reviewer_output)
    assert hosted_capacity.single_pass_characters > 2_000_000
    app.close()


def test_a_text_that_fits_the_reviewers_model_is_read_in_one_direct_pass_and_the_capacity_is_in_the_plan():
    from paperwatch.pipeline.reading.reading_plan import plan_full_text_reading

    passages = passages_of_sections(section_count=6, characters_per_section=20_000)
    sectioned = plan_full_text_reading(passages, section_max_characters=24_000, max_sections_per_paper=10)
    direct = plan_full_text_reading(
        passages,
        section_max_characters=24_000,
        max_sections_per_paper=10,
        capacity=ReadingCapacity(section_reader_characters=500_000, reviewer_characters=3_000_000),
    )
    assert len(sectioned.sections_to_read) > 1 and not sectioned.is_single_pass
    assert direct.is_single_pass and direct.plan_sha256 != sectioned.plan_sha256
    capped = plan_full_text_reading(
        passages,
        section_max_characters=24_000,
        max_sections_per_paper=10,
        capacity=ReadingCapacity(500_000, 3_000_000, single_pass_max_characters=50_000),
    )
    assert not capped.is_single_pass  # the operator's upper limit wins over the model's capacity


def test_sections_never_exceed_what_the_section_readers_model_takes():
    from paperwatch.pipeline.reading.reading_plan import plan_full_text_reading

    passages = passages_of_sections(section_count=3, characters_per_section=20_000)
    plan = plan_full_text_reading(
        passages,
        section_max_characters=24_000,
        max_sections_per_paper=50,
        capacity=ReadingCapacity(section_reader_characters=8_000, reviewer_characters=8_000),
    )
    assert len(plan.sections_to_read) >= 7


# --------------------------------------------------------------------------------------------------------------------
# Egress of commands that use a model
# --------------------------------------------------------------------------------------------------------------------


def test_model_commands_reach_only_the_configured_model_endpoints(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    policy = select_egress_policy_for_command("work", app.config)
    assert policy is not None
    assert policy.allowed_loopback_ports == frozenset({8080})
    assert not policy.resolvable_host_names and not policy.allowed_https_networks
    assert policy.refusal_reason_for_connection(("160.79.104.10", 443)) is not None  # no hosted API
    assert policy.refusal_reason_for_host_lookup("api.anthropic.com") is not None
    app.close()


def test_a_hosted_model_adds_exactly_the_anthropic_api_on_port_443():
    policy = build_model_policy(["http://127.0.0.1:8080/v1", "https://api.anthropic.com"], "work")
    assert policy.allowed_loopback_ports == frozenset({8080})
    assert policy.resolvable_host_names == frozenset({"api.anthropic.com"})
    assert policy.allowed_https_networks == frozenset(ANTHROPIC_API_NETWORKS)
    assert policy.refusal_reason_for_connection(("160.79.104.10", 443)) is None
    assert policy.refusal_reason_for_connection(("2607:6bc0::10", 443, 0, 0)) is None
    assert policy.refusal_reason_for_connection(("160.79.104.10", 80)) is not None  # HTTPS only
    assert policy.refusal_reason_for_connection(("93.184.216.34", 443)) is not None  # any other public host
    assert policy.refusal_reason_for_host_lookup("example.org") is not None
    assert not policy.allow_public_internet_https


def test_doctor_lists_every_model_and_sends_no_billed_request_without_live(tmp_path, capsys):
    import argparse

    from paperwatch.interfaces.cli.commands.doctor_command import run_doctor_command

    app = build_in_process_app(tmp_path / "home", config_replacements=SPEND_LIMIT_LINES)
    app.model_registry = hosted_registry(app, usage=TokenUsage(input_tokens=1, output_tokens=1))
    run_doctor_command(app, argparse.Namespace(live=False))
    output = capsys.readouterr().out
    assert "model:default  configuration" in output and "HOSTED" in output
    assert "what leaves this machine" in output and "paper titles, abstracts and passages" in output
    assert "SKIP  model:default  structured request: not sent" in output
    assert "refusal fallback on" in output and "last 30 days: 0 calls declined for good" in output
    assert app.model_backend.received_requests == []
    run_doctor_command(app, argparse.Namespace(live=True))
    assert len(app.model_backend.received_requests) == 1
    assert "today $0.00 of $1.00" in output
    app.close()


def test_the_worker_firewall_reaches_the_hosted_api_only_when_the_operator_opts_in():
    import subprocess
    from pathlib import Path

    deploy_dir = Path(__file__).resolve().parents[1] / "deploy"
    rules_text = subprocess.run(  # the rules as installed without the opt-in: the default model endpoint only
        ["bash", str(deploy_dir / "render_egress_rules.sh")], capture_output=True, text=True, check=True
    ).stdout
    active_worker_rules = [
        line.strip() for line in rules_text.splitlines() if line.strip().startswith('meta skuid "paperwatch-worker"')
    ]
    assert len(active_worker_rules) == 2  # the local model port, then drop everything else
    hosted_rules = [
        line.strip()[len("#HOSTED# ") :] for line in rules_text.splitlines() if line.strip().startswith("#HOSTED# ")
    ]
    assert all(rule.startswith('meta skuid "paperwatch-worker"') for rule in hosted_rules) and len(hosted_rules) == 4
    assert [rule for rule in hosted_rules if "dport 443" in rule] == [
        'meta skuid "paperwatch-worker" ip daddr @hosted_model_api_ipv4 tcp dport 443 accept',
        'meta skuid "paperwatch-worker" ip6 daddr @hosted_model_api_ipv6 tcp dport 443 accept',
    ]
    for network in ANTHROPIC_API_NETWORKS:  # the firewall's sets and the in-process guard hold the same ranges
        assert network in rules_text
    apply_script = (deploy_dir / "apply_egress_rules.sh").read_text()
    assert (
        "ALLOW_HOSTED_MODEL_API=0" in apply_script
        and "--allow-hosted-model-api) ALLOW_HOSTED_MODEL_API=1" in apply_script
    )


def test_a_final_refusal_fails_the_reading_once_without_pausing_the_model_and_status_names_it(tmp_path, capsys):
    import argparse
    import dataclasses

    from paperwatch.interfaces.cli.commands.status_command import run_status_command
    from paperwatch.models.fake_client import FakeModelClient
    from paperwatch.models.types import StopReason
    from paperwatch.roles.fake_answers import FAKE_ANSWER_BUILDERS_BY_ROLE
    from paperwatch.storage.service_health import read_service_health_state

    class DecliningReviewer(FakeModelClient):
        def complete(self, request):
            response = super().complete(request)
            if request.role_name != "reviewer":
                return response
            return dataclasses.replace(response, stop=StopReason.REFUSAL, final_answer_text="", refusal_category="bio")

    declining_model = DecliningReviewer(
        answer_builders_by_role=FAKE_ANSWER_BUILDERS_BY_ROLE,
        capabilities=HOSTED_CAPABILITIES,
        usage_per_call=TokenUsage(input_tokens=1000, output_tokens=0),
    )
    app = build_in_process_app(tmp_path / "home", config_replacements=SPEND_LIMIT_LINES)
    app.model_registry = ModelRegistry(
        {"default": RegisteredModel("default", ModelSettings(backend="fake"), declining_model)}, {}
    )
    _queue_one_reading(app)
    cycle_report = run_single_work_cycle(app, probe_paused_model_now=False)

    assert cycle_report.outcome == WorkCycleOutcome.JOB_FAILED_PERMANENTLY, cycle_report.message
    assert len(declining_model.requests_for_role("reviewer")) == 1  # neither repaired nor retried
    [job] = app.connection.execute("SELECT status, attempts, last_error_component, last_error FROM jobs").fetchall()
    assert (job["status"], job["attempts"], job["last_error_component"]) == ("failed", 1, "model")
    assert job["last_error"].startswith("declined by the model (bio)")
    assert read_service_health_state(app.connection, "model:default").paused_until is None
    [call] = app.connection.execute("SELECT outcome, refusal_category, cost_usd FROM model_calls").fetchall()
    assert (call["outcome"], call["refusal_category"]) == ("refused", "bio")
    assert call["cost_usd"] == pytest.approx(0.002)  # a declined attempt counts toward the spend

    run_status_command(app, argparse.Namespace(show_everything=True))
    status_output = capsys.readouterr().out
    assert "[model] declined by the model (bio)" in status_output
    assert "last 30 days: 1 call declined for good, 0 answered by a fallback model" in status_output
    app.close()


def _two_local_models_and_one_hosted(app) -> ModelRegistry:
    local_fake = build_fake_model_client({})
    hosted_fake = build_fake_model_client({}, capabilities=HOSTED_CAPABILITIES)
    return ModelRegistry(
        {
            "default": RegisteredModel(
                "default", ModelSettings(backend="fake", base_url="http://127.0.0.1:8080"), local_fake
            ),
            "small": RegisteredModel(
                "small", ModelSettings(backend="fake", base_url="http://127.0.0.1:8081"), local_fake
            ),
            "hosted": RegisteredModel("hosted", ModelSettings(backend="fake"), hosted_fake),
        },
        {"healthcheck": "hosted"},
    )


def test_access_check_probes_every_local_model_and_describes_each_hosted_one(tmp_path, monkeypatch):
    from paperwatch.interfaces.cli.commands import access_check_command

    probed: list[tuple[str, int]] = []

    def record_probe(host: str, port: int) -> tuple[bool, str]:
        probed.append((host, port))
        return False, "refused"

    monkeypatch.setattr(access_check_command, "_attempt_tcp_connection", record_probe)
    app = build_in_process_app(tmp_path / "home")
    app.model_registry = _two_local_models_and_one_hosted(app)

    worker_results = access_check_command._probe_network_egress(app, "worker", [])
    assert {("127.0.0.1", 8080), ("127.0.0.1", 8081)} <= set(probed)
    assert [result.check_name for result in worker_results][:2] == [
        "local model 'default' reachable",
        "local model 'small' reachable",
    ]
    collector_results = access_check_command._probe_network_egress(app, "collector", [])
    assert [result.check_name for result in collector_results if result.check_name.startswith("local model")] == [
        "local model 'default' blocked",
        "local model 'small' blocked",
    ]
    [hosted_line] = access_check_command._describe_hosted_models(app)
    assert hosted_line.check_name == "model 'hosted'"
    assert "isolation is the provider's" in hosted_line.detail and "healthcheck" in hosted_line.detail
    app.close()


def test_the_worker_waits_for_the_paused_model_it_names(tmp_path):
    from paperwatch.app.worker.loop import seconds_until_next_cycle
    from paperwatch.app.worker.work_cycle import WorkCycleReport
    from paperwatch.core.errors import ModelServiceUnavailable
    from paperwatch.models.service_guard import ensure_model_service_available
    from paperwatch.storage.service_health import record_service_outage

    app = build_in_process_app(tmp_path / "home")
    app.model_registry = _two_local_models_and_one_hosted(app)
    hosted = app.model_registry.model_named("hosted")
    record_service_outage(app.connection, hosted.service_name, "overloaded", hosted.settings, minimum_pause_seconds=600)
    with pytest.raises(ModelServiceUnavailable) as paused:
        ensure_model_service_available(app.connection, hosted, probe_now_even_if_backing_off=False)
    assert paused.value.model_name == "hosted" and "model 'hosted'" in str(paused.value)

    report = WorkCycleReport(WorkCycleOutcome.MODEL_SERVICE_PAUSED, str(paused.value), failure=paused.value)
    # The default model is not paused: a wait of the full idle poll shows the hosted model's pause was read.
    assert seconds_until_next_cycle(app, report) == pytest.approx(float(app.config.worker.idle_poll_seconds), abs=1)
    app.close()


def test_the_report_names_a_paused_hosted_model_and_never_calls_it_a_model_server(tmp_path):
    from paperwatch.core.clock import utc_now_timestamp
    from paperwatch.pipeline.reporting import report_snapshot
    from paperwatch.storage.service_health import record_service_outage

    app = build_in_process_app(tmp_path / "home")
    app.model_registry = _two_local_models_and_one_hosted(app)
    for name in ("hosted", "small"):
        model = app.model_registry.model_named(name)
        record_service_outage(app.connection, model.service_name, "overloaded", model.settings)
    description = report_snapshot._describe_model_outages(
        app.connection,
        ("1970-01-01T00:00:00Z", utc_now_timestamp()),  # a cutoff at which the pauses are in force
        {model.name: model.is_hosted for model in app.model_registry.models},
    )
    assert description is not None
    assert "hosted model 'hosted' unavailable at the cutoff" in description
    assert "local model server 'small' unavailable at the cutoff" in description
    assert "server 'hosted'" not in description
    app.close()
