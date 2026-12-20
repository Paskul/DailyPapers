"""What the dashboard API says about an off-schedule report, the next report after one, paused providers and provider
operations, and notes that are never written; and that the status-level answer stays free of error text."""

from __future__ import annotations

import argparse
from datetime import timedelta

from test_collection import test_clock  # noqa: F401  (pytest fixture)
from test_daily_report import add_reviewed_papers, app  # noqa: F401  (pytest fixtures)
from test_dashboard_snapshot import NO_SCHEDULE

from paperwatch.core.clock import format_utc_timestamp
from paperwatch.interfaces.cli.commands.report_command import run_report_command
from paperwatch.interfaces.dashboard.api_activity import build_provider_summary
from paperwatch.interfaces.dashboard.api_overview import describe_alerts
from paperwatch.interfaces.dashboard.api_reports import build_report_detail, build_report_list
from paperwatch.interfaces.dashboard.api_status import build_status
from paperwatch.interfaces.dashboard.api_values import ANONYMOUS_VIEWER, ApiRequest
from paperwatch.interfaces.dashboard.snapshot import build_dashboard_snapshot
from paperwatch.storage.dashboard_overview_queries import load_service_states
from paperwatch.storage.database import write_transaction

SECRET_ERROR = "HTTP 503 from https://api.example.org/works?search=private+phrase"


def api_request(app, moment, **query: str) -> ApiRequest:  # noqa: F811
    return ApiRequest(
        connection=app.connection,
        app_config=app.config,
        viewer=ANONYMOUS_VIEWER,
        now=moment,
        query={name: [value] for name, value in query.items()},
    )


def publish_now(app) -> None:  # noqa: F811
    assert run_report_command(app, argparse.Namespace(report_date=None, publish_early=False, publish_now=True)) == 0


def snapshot_at(app, moment) -> dict:  # noqa: F811
    return build_dashboard_snapshot(app.connection, app.config, now=moment, history_hours=24, schedule=NO_SCHEDULE)


def pause(app, service: str, until, failures: int, last_error: str | None) -> None:  # noqa: F811
    with write_transaction(app.connection):
        app.connection.execute(
            "INSERT INTO service_state (service, paused_until, consecutive_failures, last_error, last_failure_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (service, format_utc_timestamp(until), failures, last_error, format_utc_timestamp(until)),
        )


# ---- an off-schedule report -----------------------------------------------------------------------------------------


def test_a_report_cut_off_after_its_scheduled_cutoff_is_a_one_off_run_and_one_cut_off_before_it_is_early(
    app,  # noqa: F811
    test_clock,  # noqa: F811
):
    add_reviewed_papers(app, 1, strong=True)
    test_clock.advance(hours=4)  # 10:00 New York, three hours after the 07:00 scheduled cutoff
    publish_now(app)
    (report,) = build_report_list(api_request(app, test_clock()))["items"]
    assert report["published_early"] and report["cutoff_at"] > report["scheduled_cutoff_at"]
    assert report["cutoff_kind"] == "one_off"
    detail = build_report_detail(
        ApiRequest(app.connection, app.config, ANONYMOUS_VIEWER, test_clock(), path_parameter=report["report_date"])
    )
    assert detail["cutoff_kind"] == "one_off"
    assert detail["cutoff_at"] == format_utc_timestamp(test_clock())
    assert detail["scheduled_cutoff_at"] == "2026-11-16T12:00:00Z"


def test_a_report_published_before_its_scheduled_cutoff_is_early_and_a_scheduled_one_is_scheduled(
    app,  # noqa: F811
    test_clock,  # noqa: F811
):
    add_reviewed_papers(app, 1, strong=True)
    publish_now(app)  # 06:00 New York: before the 07:00 cutoff
    test_clock.advance(days=1, hours=2)  # the next day, after its cutoff: the scheduled report
    assert run_report_command(app, argparse.Namespace(report_date=None, publish_early=False)) == 0
    kinds = {
        item["report_date"]: item["cutoff_kind"] for item in build_report_list(api_request(app, test_clock()))["items"]
    }
    assert kinds == {"2026-11-16": "early", "2026-11-17": "scheduled"}


# ---- the next report after an off-schedule one ----------------------------------------------------------------------


def test_after_todays_report_is_published_early_the_next_report_is_tomorrows_everywhere(
    app,  # noqa: F811
    test_clock,  # noqa: F811
):
    add_reviewed_papers(app, 1, strong=True)
    before = snapshot_at(app, test_clock())
    assert before["now"]["report"]["next_report_date"] == "2026-11-16"  # 06:00 New York: today's cutoff is ahead
    publish_now(app)
    snapshot = snapshot_at(app, test_clock())
    report = snapshot["now"]["report"]
    assert report["next_report_date"] == "2026-11-17"
    assert report["next_cutoff"] == "2026-11-17T12:00:00Z"
    assert snapshot["plan"]["estimate"]["cutoff"] == "2026-11-17T12:00:00Z"
    report_moments = [moment["at"] for moment in snapshot["plan"]["moments"] if moment["kind"] == "report"]
    assert "2026-11-16T12:00:00Z" not in report_moments  # the run at today's time publishes nothing
    assert "2026-11-17T12:00:00Z" in report_moments
    status = build_status(api_request(app, test_clock()), snapshot)
    assert status["parts"]["report"]["next_report_date"] == "2026-11-17"
    assert status["parts"]["report"]["next_cutoff"] == "2026-11-17T12:00:00Z"
    assert not any(
        event["kind"] == "report" and event["at"] == "2026-11-16T12:00:00Z" for event in status["next_events"]
    )


def test_an_unfinished_report_of_today_is_still_the_next_report(app, test_clock):  # noqa: F811
    add_reviewed_papers(app, 1, strong=True)
    publish_now(app)
    with write_transaction(app.connection):
        app.connection.execute("UPDATE reports SET status = 'writing' WHERE report_date = '2026-11-16'")
    assert snapshot_at(app, test_clock())["now"]["report"]["next_report_date"] == "2026-11-16"


# ---- paused providers and provider operations ------------------------------------------------------------------------


def test_the_provider_summary_shows_a_paused_provider_and_a_paused_operation(app, test_clock):  # noqa: F811
    now = test_clock()
    pause(app, "provider:arxiv", now + timedelta(minutes=30), 3, SECRET_ERROR)
    pause(app, "provider:openalex/semantic_search", now + timedelta(hours=1), 2, "HTTP 429")
    pause(app, "provider:semanticscholar", now - timedelta(minutes=5), 1, "an old outage")  # over
    providers = {
        provider["provider_name"]: provider for provider in build_provider_summary(api_request(app, now))["providers"]
    }
    assert providers["arxiv"]["paused_until"] == format_utc_timestamp(now + timedelta(minutes=30))
    assert providers["arxiv"]["consecutive_failures"] == 3 and providers["arxiv"]["display_name"] == "arXiv"
    assert providers["arxiv"]["paused_operations"] == []
    openalex = providers["openalex"]
    assert openalex["paused_until"] is None  # the provider itself goes on
    (operation,) = openalex["paused_operations"]
    assert operation == {
        "operation": "semantic_search",
        "operation_name": "semantic search",
        "paused_until": format_utc_timestamp(now + timedelta(hours=1)),
        "consecutive_failures": 2,
        "message": "OpenAlex semantic search is paused until "
        f"{format_utc_timestamp(now + timedelta(hours=1))} after 2 refusals (HTTP 429); other OpenAlex requests "
        "continue",
    }
    assert providers["semanticscholar"]["paused_until"] is None  # a pause that has ended is not shown


def test_a_paused_operation_alert_names_the_route_in_words_and_says_that_other_requests_continue(
    app,  # noqa: F811
    test_clock,  # noqa: F811
):
    now = test_clock()
    pause(app, "provider:openalex/semantic_search", now + timedelta(hours=1), 2, "HTTP 429")
    pause(app, "provider:arxiv", now + timedelta(minutes=30), 3, SECRET_ERROR)
    states = {state.service: state for state in load_service_states(app.connection)}
    alerts = {alert["subject"]: alert for alert in describe_alerts(api_request(app, now), states)}
    operation_alert = alerts["OpenAlex semantic search"]
    assert operation_alert["kind"] == "provider_paused" and operation_alert["operation"] == "semantic_search"
    assert operation_alert["message"].endswith("after 2 refusals (HTTP 429); other OpenAlex requests continue")
    provider_alert = alerts["arXiv"]
    assert provider_alert["message"] == (
        f"arXiv is paused until {format_utc_timestamp(now + timedelta(minutes=30))} after 3 failures"
    )
    assert SECRET_ERROR not in provider_alert["message"] and provider_alert["last_error"] == SECRET_ERROR
    assert not any("provider:" in alert["subject"] for alert in alerts.values())


def test_the_status_answer_carries_the_pause_sentences_but_no_error_text(app, test_clock):  # noqa: F811
    now = test_clock()
    pause(app, "provider:openalex/semantic_search", now + timedelta(hours=1), 2, SECRET_ERROR)
    pause(app, "provider:arxiv", now + timedelta(minutes=30), 3, SECRET_ERROR)
    pause(app, "provider:zotero", now + timedelta(hours=2), 0, SECRET_ERROR)  # a pause that is not a failure
    status = build_status(api_request(app, now), snapshot_at(app, now))
    subjects = {alert["subject"] for alert in status["alerts"]}
    assert {"OpenAlex semantic search", "arXiv", "Zotero"} <= subjects
    paused_alert = next(alert for alert in status["alerts"] if alert["subject"] == "OpenAlex semantic search")
    assert paused_alert["paused_until"] == format_utc_timestamp(now + timedelta(hours=1))  # the page shows it locally
    assert "secret" not in repr(status).lower() and "example.org" not in repr(status)


# ---- notes never written ---------------------------------------------------------------------------------------------


def test_rows_whose_notes_are_never_written_are_an_alert_for_the_operator(app, test_clock):  # noqa: F811
    now = test_clock()
    states = {state.service: state for state in load_service_states(app.connection)}
    assert not any(alert["kind"] == "notes_never_written" for alert in describe_alerts(api_request(app, now), states))
    add_reviewed_papers(app, 1, strong=True)
    app.connection.execute("PRAGMA foreign_keys = OFF")  # the row as an altered database holds it
    app.connection.execute("UPDATE reviews SET review_id = '../../../TRAVERSAL_PROOF_review'")
    app.connection.commit()
    (alert,) = [
        alert for alert in describe_alerts(api_request(app, now), states) if alert["kind"] == "notes_never_written"
    ]
    assert alert["severity"] == "error" and alert["count"] == 1 and alert["subject"] == "notes"
    assert alert["message"].startswith("Notes never written: 1 review and 0 comparisons have an id that is not")
    status_alerts = build_status(api_request(app, now), snapshot_at(app, now))["alerts"]
    (status_alert,) = [alert for alert in status_alerts if alert["kind"] == "notes_never_written"]
    assert "TRAVERSAL_PROOF" not in repr(status_alert)
