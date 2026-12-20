"""Keep keys, signed URLs, private queries, and raw paper or model text out of service logs.

Under systemd, everything a paperwatch process prints or logs ends up in the journal, which other administrators,
backups, and crash reports may see. The full details of every failure stay in the database (jobs.last_error,
model_calls.error_message, outbound_requests), which only the paperwatch accounts and the operator can read. So the
journal gets a redacted, bounded line:
  * credential-like values in URLs and headers become "[redacted]" (api_key=, key=, token=, signature=, X-Amz-*,
    Authorization / Zotero-API-Key headers);
  * long quoted fragments are replaced by "[text omitted]": validation messages quote the model's answer or the
    paper's passages, which are untrusted and may contain private topic wording;
  * control and format characters, line breaks included, are written as visible escapes (security/terminal_text), so
    one message is one line and cannot forge another or drive a terminal that shows the log;
  * each message is capped at MAXIMUM_SERVICE_LOG_LINE_CHARACTERS.
`install_service_log_redaction` also keeps the HTTP libraries below INFO level, because httpx logs every request
URL at INFO, and an OpenAlex key travels as a query parameter.
"""

from __future__ import annotations

import logging
import re

from paperwatch.core.errors import PaperwatchError
from paperwatch.security.terminal_text import render_on_one_line

REDACTED_VALUE_TEXT = "[redacted]"
OMITTED_TEXT_MARKER = "[text omitted]"
MAXIMUM_SERVICE_LOG_LINE_CHARACTERS = 600
CUT_MARKER = " … (cut)"
CUT_BUT_STORED_MARKER = " … (full text in the database)"
# A quoted fragment longer than this is assumed to be paper or model text, not an identifier or a short reason.
MAXIMUM_KEPT_QUOTED_CHARACTERS = 60
# Libraries that would log full request URLs (with query-parameter credentials) at INFO or DEBUG.
CHATTY_HTTP_LOGGER_NAMES = ("httpx", "httpcore", "urllib3", "anthropic")

# An Anthropic API key anywhere in a text, quoted or not (the headers above catch it only next to its name).
ANTHROPIC_API_KEY_PATTERN = re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}")

SECRET_QUERY_PARAMETER_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|key|access[_-]?token|token|signature|sig|x-amz-[a-z-]+|x-goog-[a-z-]+)=([^&\s'\"<>]+)"
)
SECRET_HEADER_PATTERN = re.compile(
    r"(?i)\b(authorization|zotero-api-key|x-api-key)(['\"]?\s*[:=]\s*['\"]?)"
    r"(bearer\s+)?([^\s'\",}]+)"
)
# A line break inside the quotes does not end the fragment: model or paper text with a line break is text all the same.
QUOTED_FRAGMENT_PATTERN = re.compile(
    r"'([^']{%d,})'|\"([^\"]{%d,})\"" % (MAXIMUM_KEPT_QUOTED_CHARACTERS + 1, MAXIMUM_KEPT_QUOTED_CHARACTERS + 1)  # noqa: UP031  # keeps the regex braces readable
)


def redact_api_keys(text: str) -> str:
    """`text` with every hosted-model API key replaced; for messages that are stored or shown."""
    return ANTHROPIC_API_KEY_PATTERN.sub(REDACTED_VALUE_TEXT, text)


def redact_service_log_text(text: str, *, full_text_is_stored: bool = False) -> str:
    """The form of `text` that may be written to a service log. A message that is cut says that its full text is in
    the database only when `full_text_is_stored` (a failure that was recorded); otherwise it just says it was cut."""
    redacted_text = redact_api_keys(text)
    redacted_text = SECRET_QUERY_PARAMETER_PATTERN.sub(
        lambda match: f"{match.group(1)}={REDACTED_VALUE_TEXT}", redacted_text
    )
    redacted_text = SECRET_HEADER_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}{match.group(3) or ''}{REDACTED_VALUE_TEXT}", redacted_text
    )
    redacted_text = QUOTED_FRAGMENT_PATTERN.sub(OMITTED_TEXT_MARKER, redacted_text)
    redacted_text = render_on_one_line(redacted_text)
    if len(redacted_text) > MAXIMUM_SERVICE_LOG_LINE_CHARACTERS:
        redacted_text = redacted_text[:MAXIMUM_SERVICE_LOG_LINE_CHARACTERS] + (
            CUT_BUT_STORED_MARKER if full_text_is_stored else CUT_MARKER
        )
    return redacted_text


class ServiceLogRedactionFilter(logging.Filter):
    """Rewrites every log record's final message through redact_service_log_text."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered_message = record.getMessage()
        except Exception:  # noqa: BLE001  # a malformed record: keep only its template
            rendered_message = str(record.msg)
        record.msg = redact_service_log_text(rendered_message)
        record.args = None
        if record.exc_info:  # tracebacks can quote paper text in exception messages; keep the type only
            exception_type = record.exc_info[0].__name__ if record.exc_info[0] else "Exception"
            record.msg += f" ({exception_type}; traceback omitted from the service log)"
            record.exc_info = None
            record.exc_text = None
        return True


def install_service_log_redaction() -> None:
    """Call once after logging.basicConfig: redact every handler of the root logger, silence HTTP request logs."""
    redaction_filter = ServiceLogRedactionFilter()
    for handler in logging.getLogger().handlers:
        handler.addFilter(redaction_filter)
    for logger_name in CHATTY_HTTP_LOGGER_NAMES:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def describe_failure_for_operator(
    failure: PaperwatchError, *, message_override: str | None = None, full_text_is_stored: bool = False
) -> str:
    """One consistent line (plus an optional hint line) naming the failed component. Redacted for service logs:
    no credentials, no long quotes of paper or model text. `full_text_is_stored` is true only for a failure that
    was recorded in the database (a failed job); a settings error, for one, never is."""
    if failure.detail_lines and message_override is None:
        heading = str(failure).split("\n", 1)[0]
        description = f"paperwatch: FAILED [{failure.failed_component}] {redact_service_log_text(heading)}"
        for detail_line in failure.detail_lines:
            description += f"\n  - {redact_service_log_text(detail_line)}"
    else:
        description = (
            f"paperwatch: FAILED [{failure.failed_component}] "
            f"{redact_service_log_text(str(message_override or failure), full_text_is_stored=full_text_is_stored)}"
        )
    if failure.operator_hint:
        description += f"\n  hint: {redact_service_log_text(failure.operator_hint)}"
    return description
