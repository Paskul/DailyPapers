"""The [spend] limits hold for hosted calls whose outcome the tool cannot see: every hosted request is reserved at its
worst case in one write transaction immediately before it is sent, and the reservation stays unless the cost came
back or the request certainly cost nothing."""

from __future__ import annotations

import contextlib
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from conftest import build_in_process_app, find_unused_local_port
from fake_anthropic_server import FakeAnthropicServer
from test_anthropic_backend import (
    DUMMY_API_KEY,
    HEALTHCHECK_ROLE_TEXT,
    HOSTED_TABLE_TEXT,
    MODEL_ID,
    build_hosted_app,
    run_healthcheck,
)

from paperwatch.app.context import AppContext
from paperwatch.config import SpendSettings
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.errors import (
    ModelCallTimedOut,
    ModelServiceUnavailable,
    PaperwatchError,
    SpendLimitReached,
)
from paperwatch.interfaces.cli.commands.model_overview import describe_hosted_spend, read_current_hosted_spend
from paperwatch.models import spend_limits
from paperwatch.models.hosted_call_worst_case import prompt_token_bound, worst_case_attempt_cost_usd
from paperwatch.models.spend_limits import (
    HostedCallToReserve,
    read_hosted_spend,
    reserve_hosted_call_within_spend_limits,
)
from paperwatch.models.types import ModelPrice, StructuredRequest
from paperwatch.roles import base
from paperwatch.roles.base import hosted_call_to_reserve
from paperwatch.roles.healthcheck import HEALTHCHECK_ROLE
from paperwatch.storage.database import write_transaction
from paperwatch.storage.hosted_call_reservations import (
    ReservationState,
    insert_hosted_call_reservation,
    list_reservations,
    sum_reserved_spend,
)
from paperwatch.storage.service_health import record_service_success

ZONE_UTC = ZoneInfo("UTC")


@pytest.fixture
def fake_server():
    with FakeAnthropicServer() as server:
        yield server


@pytest.fixture
def api_key_file(tmp_path: Path) -> Path:
    key_file = tmp_path / "anthropic.key"
    key_file.write_text(DUMMY_API_KEY + "\n", encoding="utf-8")
    key_file.chmod(0o600)
    return key_file


def healthcheck_worst_case_usd(app: Any) -> float:
    model = app.model_registry.model_for_role("healthcheck")
    limits = app.model_call_settings.limits_for_role("healthcheck")
    call = hosted_call_to_reserve(
        app.model_call_settings, model, HEALTHCHECK_ROLE, limits, HEALTHCHECK_ROLE.render_user_message({}), None
    )
    assert call is not None
    return call.worst_case_usd


def build_app_with_daily_limit(
    tmp_path: Path,
    server: FakeAnthropicServer,
    api_key_file: Path,
    *,
    daily_limit_in_worst_cases: float,
    timeout_seconds: int = 120,
    extra_model_settings: str = "",
) -> Any:
    """A hosted app whose daily limit is the given multiple of one healthcheck call's worst case on that app."""
    hosted_table = HOSTED_TABLE_TEXT.format(model=MODEL_ID, base_url=server.base_url, key_file=api_key_file)
    if extra_model_settings:
        hosted_table = hosted_table.replace("\n\n[privacy]", f"\n{extra_model_settings}\n\n[privacy]")
    home_dir = tmp_path / "home"
    probe_limit_line = "daily_limit_usd = 49.0"
    app = build_in_process_app(
        home_dir,
        use_configured_model_backend=True,
        config_replacements={
            "[privacy]\nallow_hosted_models = false": hosted_table,
            "[spend]\ndaily_limit_usd = 0.0\nmonthly_limit_usd = 0.0": f"[spend]\n{probe_limit_line}\nmonthly_limit_usd = 50.0",
            HEALTHCHECK_ROLE_TEXT.format(model_name="default"): HEALTHCHECK_ROLE_TEXT.format(
                model_name="hosted"
            ).replace("timeout_seconds = 120", f"timeout_seconds = {timeout_seconds}"),
        },
    )
    worst_case_usd = healthcheck_worst_case_usd(app)
    app.close()
    config_path = home_dir / "config.toml"
    config_path.write_text(
        config_path.read_text().replace(
            probe_limit_line, f"daily_limit_usd = {worst_case_usd * daily_limit_in_worst_cases:.6f}"
        )
    )
    return AppContext.load(home_dir)


def counted_today(app: Any) -> Any:
    return read_current_hosted_spend(app)


def slow_down_answers(server: FakeAnthropicServer, seconds: float) -> None:
    build_message = server._build_message

    def slow_build_message(outcome: str, request_body: dict[str, Any]) -> dict[str, Any]:
        time.sleep(seconds)
        return build_message(outcome, request_body)

    server._build_message = slow_build_message  # type: ignore[method-assign]


# ---- timeouts, dropped connections and queued threads ----------------------------------------------------------------


def test_a_timed_out_call_is_sent_once_and_stays_counted_at_its_worst_case_so_the_next_call_is_refused(
    tmp_path, fake_server, api_key_file
):
    app = build_app_with_daily_limit(
        tmp_path, fake_server, api_key_file, daily_limit_in_worst_cases=1.5, timeout_seconds=1
    )
    worst_case_usd = healthcheck_worst_case_usd(app)
    slow_down_answers(fake_server, 2.5)

    with pytest.raises(ModelCallTimedOut):
        run_healthcheck(app)
    with pytest.raises(SpendLimitReached) as refused:
        run_healthcheck(app)

    assert len(fake_server.received_message_requests) == 1  # no SDK retry, and nothing sent after the limit
    spend = counted_today(app)
    assert spend.today_usd == pytest.approx(worst_case_usd)
    assert spend.reserved_today.unknown_usd == pytest.approx(worst_case_usd)
    assert spend.today_usd <= app.config.spend.daily_limit_usd
    assert "unknown outcome" in str(refused.value)
    [reservation] = list_reservations(app.connection, datetime.now(UTC) - timedelta(days=1))
    assert reservation.state == ReservationState.UNKNOWN
    app.close()


def test_dropped_connections_keep_their_reservations_so_an_outage_retried_forever_ends_at_the_limit(
    tmp_path, fake_server, api_key_file
):
    app = build_app_with_daily_limit(tmp_path, fake_server, api_key_file, daily_limit_in_worst_cases=2.5)
    worst_case_usd = healthcheck_worst_case_usd(app)
    fake_server.scripted_outcomes = ["drop"] * 10
    outcomes = []
    for _attempt in range(5):  # the worker retries an outage without using up an attempt
        record_service_success(app.connection, "model:hosted")  # the back-off has passed
        try:
            run_healthcheck(app)
        except PaperwatchError as failure:
            outcomes.append(type(failure).__name__)

    assert outcomes == ["ModelServiceUnavailable"] * 2 + ["SpendLimitReached"] * 3
    assert len(fake_server.received_message_requests) == 2
    spend = counted_today(app)
    assert spend.reserved_today.unknown_usd == pytest.approx(2 * worst_case_usd)
    assert spend.today_usd <= app.config.spend.daily_limit_usd
    app.close()


def test_threads_queued_for_the_one_slot_decide_after_their_wait_and_send_nothing_past_the_limit(
    tmp_path, fake_server, api_key_file
):
    """Four threads (each with its own connection, as concurrent jobs or processes have) pass the early check at
    zero; the first call times out and keeps its reservation; the three that waited for the slot are refused."""
    app = build_app_with_daily_limit(
        tmp_path, fake_server, api_key_file, daily_limit_in_worst_cases=1.5, timeout_seconds=1
    )
    home_dir = app.config.home_dir
    app.close()
    slow_down_answers(fake_server, 2.0)
    outcomes: list[str] = []
    start_together = threading.Barrier(4)

    def one_call() -> None:
        thread_app = AppContext.load(home_dir)
        try:
            start_together.wait()
            run_healthcheck(thread_app)
            outcomes.append("ok")
        except PaperwatchError as failure:
            outcomes.append(type(failure).__name__)
        finally:
            thread_app.close()

    threads = [threading.Thread(target=one_call) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["ModelCallTimedOut"] + ["SpendLimitReached"] * 3
    assert len(fake_server.received_message_requests) == 1
    final_app = AppContext.load(home_dir)
    assert counted_today(final_app).today_usd <= final_app.config.spend.daily_limit_usd
    final_app.close()


def test_threads_queued_for_the_slot_all_run_when_each_answered_call_releases_its_reservation(
    tmp_path, fake_server, api_key_file
):
    app = build_app_with_daily_limit(
        tmp_path, fake_server, api_key_file, daily_limit_in_worst_cases=2.5
    )  # one running, one checking early
    home_dir = app.config.home_dir
    app.close()
    slow_down_answers(fake_server, 0.3)
    outcomes: list[str] = []

    def one_call() -> None:
        thread_app = AppContext.load(home_dir)
        try:
            run_healthcheck(thread_app)
            outcomes.append("ok")
        except PaperwatchError as failure:
            outcomes.append(type(failure).__name__)
        finally:
            thread_app.close()

    threads = [threading.Thread(target=one_call) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    final_app = AppContext.load(home_dir)
    spend = counted_today(final_app)
    recorded_usd = final_app.connection.execute("SELECT SUM(cost_usd) FROM model_calls").fetchone()[0]
    assert outcomes == ["ok"] * 4
    assert spend.reserved_today.total_usd == 0.0
    assert spend.today_usd == pytest.approx(recorded_usd)
    assert spend.today_usd <= final_app.config.spend.daily_limit_usd
    final_app.close()


# ---- what keeps and what releases a reservation -----------------------------------------------------------------------


class StopDuringTheCall(BaseException):
    """Stands for the worker's stop request arriving while the request is out."""


def test_a_call_stopped_while_its_request_is_out_keeps_its_reservation(tmp_path, fake_server, api_key_file):
    app = build_app_with_daily_limit(tmp_path, fake_server, api_key_file, daily_limit_in_worst_cases=3)
    backend = app.model_registry.model_for_role("healthcheck").backend

    def stopped(request: StructuredRequest) -> Any:
        raise StopDuringTheCall

    backend.complete = stopped
    with pytest.raises(StopDuringTheCall):
        run_healthcheck(app)

    [reservation] = list_reservations(app.connection, datetime.now(UTC) - timedelta(days=1))
    assert reservation.state == ReservationState.UNKNOWN
    assert "stopped" in (reservation.note or "")
    assert reservation.reserved_usd == pytest.approx(healthcheck_worst_case_usd(app))
    app.close()


@pytest.mark.parametrize("scripted_outcome", ["400", "401", "429"])
def test_an_error_the_provider_does_not_bill_releases_the_reservation(
    tmp_path, fake_server, api_key_file, scripted_outcome
):
    app = build_app_with_daily_limit(tmp_path, fake_server, api_key_file, daily_limit_in_worst_cases=3)
    fake_server.scripted_outcomes = [scripted_outcome]
    with pytest.raises(PaperwatchError):
        run_healthcheck(app)

    assert list_reservations(app.connection, datetime.now(UTC) - timedelta(days=1)) == []
    assert app.connection.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0] == 1
    app.close()


def test_a_server_error_keeps_the_reservation_because_the_request_may_have_been_billed(
    tmp_path, fake_server, api_key_file
):
    app = build_app_with_daily_limit(tmp_path, fake_server, api_key_file, daily_limit_in_worst_cases=3)
    fake_server.scripted_outcomes = ["529"]
    with pytest.raises(ModelServiceUnavailable):
        run_healthcheck(app)

    [reservation] = list_reservations(app.connection, datetime.now(UTC) - timedelta(days=1))
    assert reservation.state == ReservationState.UNKNOWN
    app.close()


def test_a_connection_that_never_opened_releases_the_reservation(tmp_path, fake_server, api_key_file):
    closed_port_url = f"http://127.0.0.1:{find_unused_local_port()}"
    app = build_app_with_daily_limit(tmp_path, fake_server, api_key_file, daily_limit_in_worst_cases=3)
    app.close()
    config_path = tmp_path / "home" / "config.toml"
    config_path.write_text(config_path.read_text().replace(fake_server.base_url, closed_port_url))
    app = AppContext.load(tmp_path / "home")

    with pytest.raises(ModelServiceUnavailable) as raised:
        run_healthcheck(app)

    assert raised.value.request_certainly_unbilled
    assert list_reservations(app.connection, datetime.now(UTC) - timedelta(days=1)) == []
    app.close()


def test_an_answered_call_replaces_its_reservation_with_its_cost(tmp_path, fake_server, api_key_file):
    app = build_app_with_daily_limit(tmp_path, fake_server, api_key_file, daily_limit_in_worst_cases=3)
    run_healthcheck(app)

    assert list_reservations(app.connection, datetime.now(UTC) - timedelta(days=1)) == []
    recorded_usd = app.connection.execute("SELECT cost_usd FROM model_calls").fetchone()[0]
    assert counted_today(app).today_usd == pytest.approx(recorded_usd)
    app.close()


# ---- the worst case --------------------------------------------------------------------------------------------------


def test_the_refusal_fallback_reserves_a_second_attempt_at_the_dearest_fallback_price(
    tmp_path, fake_server, api_key_file
):
    with_fallback = build_hosted_app(tmp_path / "with", fake_server, api_key_file)
    worst_with = healthcheck_worst_case_usd(with_fallback)
    with_fallback.close()

    app_without = build_app_with_daily_limit(
        tmp_path / "off",
        fake_server,
        api_key_file,
        daily_limit_in_worst_cases=1.0,
        extra_model_settings='refusal_fallback = "off"',
    )
    worst_without = healthcheck_worst_case_usd(app_without)
    request = StructuredRequest(
        role_name="healthcheck",
        system_prompt=HEALTHCHECK_ROLE.system_prompt,
        user_message=HEALTHCHECK_ROLE.render_user_message({}),
        output_schema_name="healthcheck_output",
        output_schema=HEALTHCHECK_ROLE.output_schema,
        max_output_tokens=2048,
        timeout_seconds=120.0,
        reasoning_effort="low",
    )
    dearest_fallback = ModelPrice(10.0, 50.0, 1.0, 12.50)
    assert worst_with == pytest.approx(
        worst_without + worst_case_attempt_cost_usd(dearest_fallback, prompt_token_bound(request), 2048), abs=1e-6
    )
    app_without.close()


def test_a_limit_between_the_worst_cases_admits_the_call_only_without_the_fallback(tmp_path, fake_server, api_key_file):
    """The limit of 1.0 worst case without the fallback: that call fits; the same call with the fallback does not."""
    app_without = build_app_with_daily_limit(
        tmp_path / "off",
        fake_server,
        api_key_file,
        daily_limit_in_worst_cases=1.0,
        extra_model_settings='refusal_fallback = "off"',
    )
    run_healthcheck(app_without)
    limit_usd = app_without.config.spend.daily_limit_usd
    app_without.close()

    app_with = build_in_process_app(
        tmp_path / "on" / "home",
        use_configured_model_backend=True,
        config_replacements={
            "[privacy]\nallow_hosted_models = false": HOSTED_TABLE_TEXT.format(
                model=MODEL_ID, base_url=fake_server.base_url, key_file=api_key_file
            ),
            "[spend]\ndaily_limit_usd = 0.0\nmonthly_limit_usd = 0.0": (
                f"[spend]\ndaily_limit_usd = {limit_usd:.6f}\nmonthly_limit_usd = 50.0"
            ),
            HEALTHCHECK_ROLE_TEXT.format(model_name="default"): HEALTHCHECK_ROLE_TEXT.format(model_name="hosted"),
        },
    )
    with pytest.raises(SpendLimitReached):
        run_healthcheck(app_with)
    assert len(fake_server.received_message_requests) == 1
    app_with.close()


def test_the_prompt_bound_counts_every_utf8_byte_and_the_long_prompt_price_applies_above_its_threshold():
    request = StructuredRequest(
        role_name="r",
        system_prompt="s" * 10,
        user_message="\u00e9" * 50_001,  # two bytes each
        output_schema_name="r_output",
        output_schema={"type": "object"},
        max_output_tokens=1000,
        timeout_seconds=1.0,
        reasoning_effort="low",
    )
    prompt_tokens = prompt_token_bound(request)
    assert prompt_tokens >= 10 + 100_002
    tiered = ModelPrice(
        1.0, 2.0, 0.1, 1.25, long_prompt_threshold_tokens=100_000, long_prompt_price=ModelPrice(3, 6, 1, 4)
    )
    assert worst_case_attempt_cost_usd(tiered, prompt_tokens, 1000) == pytest.approx(
        (prompt_tokens * 4 + 1000 * 6) / 1_000_000
    )


def test_a_local_model_makes_no_reservation_and_no_extra_write(tmp_path, monkeypatch):
    app = build_in_process_app(tmp_path / "home")

    def must_not_be_called(*arguments: Any, **keyword_arguments: Any) -> str:
        raise AssertionError("a local model call made a spend reservation")

    monkeypatch.setattr(base, "reserve_hosted_call_within_spend_limits", must_not_be_called)
    with contextlib.suppress(PaperwatchError):  # the offline fake's answer to an empty input may fail the check
        run_healthcheck(app)

    assert app.connection.execute("SELECT COUNT(*) FROM hosted_call_reservations").fetchone()[0] == 0
    app.close()


# ---- the decision across connections and periods ---------------------------------------------------------------------


def test_two_connections_racing_for_the_last_room_cannot_both_reserve_it(tmp_path, monkeypatch):
    """The per-process lock is replaced by nothing, so only the write transaction keeps the two apart, as it does
    between two processes."""
    monkeypatch.setattr(spend_limits, "HOSTED_SPEND_LOCK", contextlib.nullcontext())
    app = build_in_process_app(tmp_path / "home")
    home_dir = app.config.home_dir
    app.close()
    spend_settings = SpendSettings(daily_limit_usd=1.0, monthly_limit_usd=10.0)
    outcomes: list[str] = []
    first_holds_the_transaction = threading.Event()

    def first_connection() -> None:
        first_app = AppContext.load(home_dir)
        with write_transaction(first_app.connection):  # what a reservation does, held a little longer
            spend = read_hosted_spend(first_app.connection, datetime.now(UTC), ZONE_UTC)
            assert spend.today_usd == 0.0
            first_holds_the_transaction.set()
            time.sleep(0.5)
            insert_hosted_call_reservation(
                first_app.connection,
                model_name="hosted",
                role_name="reviewer",
                job_id=None,
                reserved_usd=0.8,
                process_token=None,
            )
        outcomes.append("first reserved")
        first_app.close()

    racer = threading.Thread(target=first_connection)
    racer.start()
    first_holds_the_transaction.wait()
    second_app = AppContext.load(home_dir)
    with pytest.raises(SpendLimitReached):
        reserve_hosted_call_within_spend_limits(
            second_app.connection,
            spend_settings,
            ZONE_UTC,
            datetime.now(UTC),
            HostedCallToReserve("hosted", "reviewer", None, 0.8, None),
        )
    racer.join()
    second_app.close()
    assert outcomes == ["first reserved"]


def test_reservations_count_in_their_own_day_and_age_out_with_it(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    now = datetime.now(UTC)
    for reserved_at, state in ((now - timedelta(days=2), "unknown"), (now, "running")):
        insert_hosted_call_reservation(
            app.connection,
            model_name="hosted",
            role_name="reviewer",
            job_id=None,
            reserved_usd=1.0,
            process_token=None,
            state=ReservationState(state),
            reserved_at=reserved_at,
        )
    spend = read_hosted_spend(app.connection, now, ZONE_UTC)
    assert spend.reserved_today.running_usd == 1.0
    assert spend.reserved_today.unknown_usd == 0.0
    assert spend.today_usd == 1.0
    two_days = sum_reserved_spend(app.connection, now - timedelta(days=3), now + timedelta(days=1))
    assert two_days.total_usd == 2.0
    app.close()


def test_a_running_reservation_whose_process_died_is_shown_as_an_unknown_outcome(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    insert_hosted_call_reservation(
        app.connection,
        model_name="hosted",
        role_name="reviewer",
        job_id=None,
        reserved_usd=0.5,
        process_token="p-ended-process",
    )
    alive = read_hosted_spend(app.connection, datetime.now(UTC), ZONE_UTC, lambda token: True)
    ended = read_hosted_spend(app.connection, datetime.now(UTC), ZONE_UTC, lambda token: False)
    assert (alive.reserved_today.running_usd, alive.reserved_today.unknown_usd) == (0.5, 0.0)
    assert (ended.reserved_today.running_usd, ended.reserved_today.unknown_usd) == (0.0, 0.5)
    app.close()


def test_status_shows_how_much_of_the_counted_spend_is_reserved(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    insert_hosted_call_reservation(
        app.connection,
        model_name="hosted",
        role_name="reviewer",
        job_id=None,
        reserved_usd=0.25,
        process_token=None,
        state=ReservationState.UNKNOWN,
    )
    line = describe_hosted_spend(app, read_current_hosted_spend(app))
    assert "today $0.25" in line
    assert "$0.25 for calls with an unknown outcome" in line
    app.close()


def test_a_call_refused_only_because_of_running_calls_is_tried_again_soon(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    insert_hosted_call_reservation(
        app.connection,
        model_name="hosted",
        role_name="reviewer",
        job_id=None,
        reserved_usd=0.8,
        process_token=None,
    )
    now = datetime.now(UTC)
    with pytest.raises(SpendLimitReached) as refused:
        reserve_hosted_call_within_spend_limits(
            app.connection,
            SpendSettings(daily_limit_usd=1.0, monthly_limit_usd=10.0),
            ZONE_UTC,
            now,
            HostedCallToReserve("hosted", "reviewer", None, 0.5, None),
        )
    assert refused.value.resumes_at is not None
    assert refused.value.resumes_at <= now + spend_limits.RECHECK_AFTER_RUNNING_CALLS
    assert "calls running now" in str(refused.value)
    app.close()


def test_a_rejected_request_is_still_refused_before_sending_when_its_worst_case_does_not_fit(
    tmp_path, fake_server, api_key_file
):
    app = build_app_with_daily_limit(tmp_path, fake_server, api_key_file, daily_limit_in_worst_cases=0.5)
    with pytest.raises(SpendLimitReached):
        run_healthcheck(app)
    assert fake_server.received_message_requests == []
    assert app.connection.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0] == 0
    app.close()


def test_the_dashboard_queries_report_the_reservations_the_limit_counts(tmp_path):
    from paperwatch.storage.dashboard_model_queries import load_model_usage_by_day
    from paperwatch.storage.dashboard_overview_queries import load_hosted_spend_reservations

    app = build_in_process_app(tmp_path / "home")
    for reserved_usd, state in ((0.25, ReservationState.RUNNING), (0.5, ReservationState.UNKNOWN)):
        insert_hosted_call_reservation(
            app.connection,
            model_name="hosted",
            role_name="reviewer",
            job_id=None,
            reserved_usd=reserved_usd,
            process_token=None,
            state=state,
        )
    day_start = datetime.now(UTC) - timedelta(days=1)
    [usage_day] = load_model_usage_by_day(app.connection, format_utc_timestamp(day_start))
    assert (usage_day.model_name, usage_day.calls) == ("hosted", 0)
    assert (usage_day.reserved_running_usd, usage_day.reserved_unknown_usd) == (0.25, 0.5)
    overview = load_hosted_spend_reservations(
        app.connection, format_utc_timestamp(day_start), format_utc_timestamp(day_start + timedelta(days=2))
    )
    assert (overview.running_usd, overview.unknown_usd) == (0.25, 0.5)
    spend = read_hosted_spend(app.connection, datetime.now(UTC), ZONE_UTC)
    assert spend.reserved_today.total_usd == overview.running_usd + overview.unknown_usd
    app.close()
