"""Error types. Every error names the component that failed so the CLI can tell the operator where to look.

Three class attributes drive recovery behaviour in the worker:
  * `is_service_outage`: True means the whole service is down (e.g. the local model server or the hosted API). The worker pauses
    every job that needs that service, releases the current job without charging it an attempt, and backs off.
  * `ends_job_immediately`: True means retrying the same input cannot help (e.g. the answer was still invalid after
    its one repair attempt). The job fails now with its reason retained, and the worker moves on.
  * `model_call_outcome`: the label written to the `model_calls` log when the error happened during a model call.
An instance may also carry `resumes_at`: the moment the work can usefully be tried again (SpendLimitReached: the
next day or month). The worker holds the job back until then without charging an attempt.
A model backend sets `request_certainly_unbilled` on an error when the provider certainly did not bill the request
(it was never sent, or the provider refused it with an error it does not bill); the hosted spend reservation of the
call is then released instead of kept (models/spend_limits.py).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any


class PaperwatchError(Exception):
    failed_component: str = "paperwatch"
    process_exit_code: int = 1
    is_service_outage: bool = False
    ends_job_immediately: bool = False
    model_call_outcome: str = "error"
    # An error that reports several separate problems lists them here, and the command line shows each on a line of
    # its own instead of cutting one long message (the first line of the message is then the heading).
    detail_lines: tuple[str, ...] = ()

    def __init__(self, message: str, *, operator_hint: str | None = None) -> None:
        super().__init__(message)
        self.operator_hint = operator_hint
        self.resumes_at: datetime | None = None
        self.model_name: str | None = None  # the configured model an outage concerns, when one does
        self.request_certainly_unbilled = False


class ConfigurationError(PaperwatchError):
    failed_component = "config"
    process_exit_code = 2


class TopicChangeRejected(ConfigurationError):
    """A topic change that would leave a topic invalid or name one that does not exist; nothing was written."""

    failed_component = "topics"


class ModelServiceUnavailable(PaperwatchError):
    """A model backend cannot be reached, is still loading, is overloaded or rate-limiting, or returned a
    server-side error. `retry_after_seconds` is the service's own Retry-After, honoured as the minimum pause."""

    failed_component = "model"
    process_exit_code = 3
    is_service_outage = True
    model_call_outcome = "unavailable"

    def __init__(
        self, message: str, *, operator_hint: str | None = None, retry_after_seconds: float | None = None
    ) -> None:
        super().__init__(message, operator_hint=operator_hint)
        self.retry_after_seconds = retry_after_seconds


class ModelCredentialsRejected(ConfigurationError):
    """A hosted model refused the key (or the account's billing). Nothing works until the operator fixes it, so it
    pauses that model like an outage and no job is charged an attempt."""

    is_service_outage = True
    model_call_outcome = "credentials_rejected"


class SpendLimitReached(PaperwatchError):
    """A hosted call was not made because today's or this month's hosted spend reached its [spend] limit. Not an
    outage: nothing is paused, and the job waits, without using an attempt, until `resumes_at` (the next day or
    month in the report timezone)."""

    failed_component = "model"
    process_exit_code = 14
    model_call_outcome = "spend_limit"

    def __init__(self, message: str, *, resumes_at: datetime, operator_hint: str | None = None) -> None:
        super().__init__(message, operator_hint=operator_hint)
        self.resumes_at = resumes_at


class DatabaseError(PaperwatchError):
    failed_component = "database"
    process_exit_code = 4


class UnrecognizedDatabaseFile(DatabaseError):
    """The database file was read and is not a paperwatch database of the supported layout: it is not SQLite at all
    (`found_application_id` is None), another program's file, or a database with another schema version. paperwatch
    refuses it and never modifies it. The message names what was found and what is expected."""

    def __init__(
        self,
        database_path: Path,
        *,
        found_schema_version: int,
        found_application_id: int | None,
        expected_schema_version: int,
        expected_application_id: int,
    ) -> None:
        if found_application_id is None:
            message = f"{database_path} is not a SQLite database"
            hint = (
                "check that the path is the paperwatch database (`state/paperwatch.sqlite3` in the home); "
                "restore it from a backup if the file was damaged"
            )
        elif found_application_id not in (0, expected_application_id):
            message = (
                f"{database_path} is a SQLite database of another program (application id {found_application_id}, "
                f"paperwatch's is {expected_application_id})"
            )
            hint = "check that the path is the paperwatch database; paperwatch never changes another program's file"
        else:
            message = (
                f"{database_path} has schema version {found_schema_version} and application id "
                f"{found_application_id}; this paperwatch expects schema version {expected_schema_version} and "
                f"application id {expected_application_id}, and does not upgrade it"
            )
            hint = (
                "if it is a database from an earlier paperwatch, move the `state` directory out of the paperwatch "
                "home (keep it if you need its data), then run `paperwatch init` to create a new database"
            )
        super().__init__(message, operator_hint=hint)
        self.database_path = database_path


class ModelOutputInvalid(PaperwatchError):
    """The model answered, but the answer is not valid JSON, violates the role schema, or fails host checks.

    `rejected_answer_text` and `problems` let the role layer ask for one bounded repair (paperwatch.roles.base)."""

    failed_component = "model-output"
    process_exit_code = 5
    model_call_outcome = "invalid_output"

    def __init__(
        self,
        message: str,
        *,
        operator_hint: str | None = None,
        rejected_answer_text: str | None = None,
        problems: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message, operator_hint=operator_hint)
        self.rejected_answer_text = rejected_answer_text
        self.problems = problems or (message,)
        # Set by paperwatch.roles.base: a corrected version of the answer that passes every host check (roles that
        # support "fix, then drop", roles/answer_salvage.py), and the response it came from.
        self.salvage: Any = None
        self.model_response: Any = None


class ModelOutputRejectedAfterRepair(ModelOutputInvalid):
    """The answer was still invalid after its one repair attempt. The job fails with this reason."""

    ends_job_immediately = True


class ModelOutputTruncated(ModelOutputInvalid):
    """The role hit its hard output-token limit before finishing (reasoning tokens count toward it)."""

    model_call_outcome = "truncated"


class ModelRefusedRequest(PaperwatchError):
    """The model declined the request (a safety refusal). Never repaired: the same input would be refused again,
    so the job fails now with the refusal named."""

    failed_component = "model"
    process_exit_code = 5
    ends_job_immediately = True
    model_call_outcome = "refused"


class ModelCallTimedOut(PaperwatchError):
    """The role hit its hard time limit. Charged to the job (a long paper), not treated as a server outage."""

    failed_component = "model"
    process_exit_code = 5
    model_call_outcome = "timeout"


class ModelRequestRejected(PaperwatchError):
    """The backend refused this specific request (HTTP 4xx), e.g. the prompt exceeds the context window."""

    failed_component = "model"
    process_exit_code = 5
    model_call_outcome = "rejected"


class ModelPromptExceedsContextBudget(ModelRequestRejected):
    """Refused locally before sending: the prompt plus the role's reserved output (reasoning and final answer) would
    not fit the model's context window. The same input would be refused again, so the job fails now."""

    ends_job_immediately = True
    model_call_outcome = "over_context_budget"


class InferenceLockTimeout(PaperwatchError):
    """Another process held the shared one-request-at-a-time inference lock for too long."""

    failed_component = "inference-lock"
    process_exit_code = 6
    model_call_outcome = "lock_timeout"


class ModelCallDeadlineExceeded(ModelCallTimedOut):
    """A caller's overall deadline (e.g. the report writer's) ran out before or during a model call."""

    model_call_outcome = "deadline_exceeded"


class ModelBatchRequestFailed(PaperwatchError):
    """A role call that waited for a batch came back errored, canceled or expired (not billed). It counts as a
    failed call: the job retries under the usual rules. The retry of an errored or expired request is sent directly;
    that of a canceled one records a new batch request (roles/batch_route.py)."""

    failed_component = "model"
    process_exit_code = 5
    model_call_outcome = "batch_failed"


class ReportNotDueYet(PaperwatchError):
    """`report --date D` asked for a report whose scheduled cutoff has not passed."""

    failed_component = "report"
    process_exit_code = 13


class ReportPublicationInProgress(PaperwatchError):
    """Another `report` process holds the publication lock; one publication process at a time."""

    failed_component = "report"
    process_exit_code = 13


class SourceInputError(PaperwatchError):
    failed_component = "source"
    process_exit_code = 7


class SourceRecordNotFound(SourceInputError):
    """The provider answered 404/410 for this specific record. Paper-specific, so it is charged to the job."""


class SourceResponseRejected(SourceInputError):
    """A provider response broke a bound: too large, too slow, wrong content type, or bad compression."""


class ProviderUnavailable(PaperwatchError):
    """A provider, or one operation of it, is down, rate-limiting us, or refusing our credentials. Collection from
    it (or from that operation) pauses.

    `refused_locally` is True when the gateway refused the request before sending anything, because a pause was in
    force: nothing was asked for the record, so a stage must not count it as an attempt for that record. It is False
    when the request itself was sent and failed (an error status, a timeout, a connection error).
    `refusal_may_pass` is True when the provider refused the sent request with a status that says "later" (429, 502,
    503, 504) and the one retry did not cure it: a rate limit or a passing outage rather than a fault of the record.
    `rate_limited` is True when that refusal was HTTP 429 (also when the day's allowance was reported spent): it says
    something about the caller's rate, never about the record asked for."""

    failed_component = "source"
    process_exit_code = 7
    is_service_outage = True

    def __init__(
        self,
        message: str,
        *,
        provider_name: str,
        retry_after_seconds: float | None = None,
        operator_hint: str | None = None,
        paused_until: datetime | None = None,
        refused_locally: bool = False,
    ) -> None:
        super().__init__(message, operator_hint=operator_hint)
        self.provider_name = provider_name
        self.retry_after_seconds = retry_after_seconds  # the provider's own Retry-After, honoured as a minimum pause
        self.paused_until = paused_until  # the end of the pause in force after this error, when known
        self.refused_locally = refused_locally
        self.refusal_may_pass = False
        self.rate_limited = False


class SourceAccessDenied(PaperwatchError):
    """A request was refused by paperwatch's own access rules, before or during the network call.

    Examples: a host, path, or parameter outside the read-only provider rules; a redirect to an unlisted host; a
    connection target in a private, loopback, link-local, or reserved range; an id that is not a known source record.
    These are never retried automatically: the same request would be refused again.
    """

    failed_component = "source-access"
    process_exit_code = 10


class SourceCredentialRequired(SourceAccessDenied):
    """The provider serves this request only with a credential the operator has not configured (e.g. OpenAlex
    pages after the first). Refused locally, before anything is sent; not an outage, so nothing is paused."""


class SourceRequestBudgetExhausted(SourceAccessDenied):
    """The provider's daily request budget is used up. Collection from it resumes the next UTC day."""


class ExtractionError(PaperwatchError):
    """The sandboxed PDF/XML extractor failed, returned too much output, or is not set up."""

    failed_component = "extractor"
    process_exit_code = 11


class ExtractionTimedOut(ExtractionError):
    """The extractor exceeded its time limit; the container was killed. Charged to that one source file."""


class ExtractorUnavailable(ExtractionError):
    """The extractor could not run at all: the container runtime failed to start, its daemon is down, or the image
    is missing. A problem of the setup, not of the source file, so the file waits for a later run."""


class ScreeningUnavailable(PaperwatchError):
    """The pinned sentence-embedding model is missing, does not match its pinned hashes, or cannot run. Candidates
    wait unscored (nothing is promoted on partial signals) until the model is installed."""

    failed_component = "screening"
    process_exit_code = 12


class OutputWriteError(PaperwatchError):
    failed_component = "output"
    process_exit_code = 8


class UnsafeOutputPath(OutputWriteError):
    """A file path would leave the directory it belongs in, or be built from a value that is not an internal id (a
    database another account can write is untrusted for file names). Nothing was written."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            operator_hint=(
                "paperwatch builds file names only from its own ids; a different value means the database or a "
                "restored backup was altered, or a directory was replaced by a link. Check who can write the state "
                "directory and the output directory."
            ),
        )


class LinkInPlaceOfFile(OutputWriteError):
    """A file paperwatch creates, appends to, truncates or changes the mode of is a symbolic link or not a regular
    file. Nothing was opened through it."""

    def __init__(self, file_path: Path, found: str) -> None:
        super().__init__(
            f"{file_path} is {found}; paperwatch writes only regular files there and did not follow it",
            operator_hint=(
                "remove that entry (paperwatch creates the file again) and check who can write its directory: "
                "another account may have placed it there"
            ),
        )
        self.file_path = file_path


class UnexpectedWorkerError(PaperwatchError):
    """A bug or unknown job kind inside the worker. Charged to the job so it cannot loop forever."""

    failed_component = "worker"
    process_exit_code = 9


class SchedulerAlreadyRunning(PaperwatchError):
    """Another `paperwatch run` already supervises this home."""

    failed_component = "scheduler"
    process_exit_code = 16


class DemoHomeRefused(PaperwatchError):
    """`paperwatch demo` was pointed at a directory that holds something other than a demo home."""

    failed_component = "demo"
    process_exit_code = 17
