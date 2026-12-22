"""`paperwatch init`: create the home layout, write default config files (never overwriting), create the database or
migrate an older one (after a copy of it), and import topics.toml into a database that has no topics yet.

What init creates is private to the account (core/private_file_creation.py): the home and its state, cache and local-sources
directories 0700, config.toml and topics.toml 0600, the database 0600 (its -wal and -shm files follow it). Existing
files and directories keep their modes. The report and note directories are created with the default mode: where and
how reports are published is the user's choice."""

from __future__ import annotations

import argparse
import json
import shlex
from importlib import resources
from pathlib import Path

from paperwatch.config import CONFIG_FILE_NAME, TOPICS_FILE_NAME, AppConfig, load_app_config
from paperwatch.config.machine_timezone import detect_machine_timezone_name
from paperwatch.config.removed_settings import describe_retired_settings
from paperwatch.core.errors import ConfigurationError, DatabaseError
from paperwatch.core.plurals import count_noun
from paperwatch.core.private_file_creation import (
    create_private_directory,
    create_private_empty_file,
    write_new_private_text_file,
)
from paperwatch.models.embedding_model_registry import look_up_pinned_embedding_model
from paperwatch.storage.database import (
    DatabaseFileState,
    initialize_database,
    inspect_database_file,
    open_initialized_database,
)
from paperwatch.storage.database_snapshot import MIGRATION_BACKUPS_KEPT
from paperwatch.storage.process_liveness import find_live_process_ids
from paperwatch.storage.topic_store import count_topics
from paperwatch.topics.topic_file import apply_topic_entries, read_topics_file


def run_init_command(home_dir: Path, arguments: argparse.Namespace | None = None) -> int:
    home_dir = home_dir.expanduser().resolve()
    create_private_directory(home_dir)

    for template_file_name in (CONFIG_FILE_NAME, TOPICS_FILE_NAME):
        destination_path = home_dir / template_file_name
        if destination_path.exists():
            print(f"kept     {destination_path} (already exists)")
            continue
        template_text = resources.files("paperwatch.config.templates").joinpath(template_file_name).read_text("utf-8")
        if template_file_name == CONFIG_FILE_NAME:
            template_text = with_detected_timezone_written_out(template_text)
        if not write_new_private_text_file(destination_path, template_text):
            print(f"kept     {destination_path} (already exists)")
            continue
        print(f"created  {destination_path}")

    app_config = load_app_config(home_dir)  # validates what is on disk, including user edits
    if app_config.retired_settings:
        print(f"settings {describe_retired_settings(app_config.retired_settings)}")
    for private_directory_path in (app_config.state_dir, app_config.source_cache_dir, app_config.local_sources_dir):
        create_private_directory(private_directory_path)
    for output_directory_path in (app_config.paper_notes_dir, app_config.daily_reports_dir):
        output_directory_path.mkdir(parents=True, exist_ok=True)
    create_private_empty_file(app_config.database_path)

    _refuse_to_migrate_while_paperwatch_runs(app_config)
    initialization = initialize_database(app_config.database_path)
    if initialization.created_schema:
        print(f"database {app_config.database_path} created (schema v{initialization.version_after})")
    elif initialization.version_before == initialization.version_after:
        print(f"database {app_config.database_path} is current (schema v{initialization.version_after})")
    else:
        print(
            f"database {app_config.database_path} migrated "
            f"v{initialization.version_before} -> v{initialization.version_after}"
        )
    if initialization.backup_path is not None:
        print(
            f"backup   {initialization.backup_path} (the database as it was; "
            f"the newest {MIGRATION_BACKUPS_KEPT} such copies are kept)"
        )

    has_topics = _import_topics_file_into_empty_database(app_config.database_path, home_dir / TOPICS_FILE_NAME)
    next_steps = describe_next_steps(
        home_dir, has_topics=has_topics, embedding_model_missing=_embedding_model_is_missing(app_config)
    )
    print(f"\npaperwatch home ready at {home_dir}\n{next_steps}")
    return 0


def _refuse_to_migrate_while_paperwatch_runs(app_config: AppConfig) -> None:
    """A process that was started before an update goes on with the old code, also on the migrated database."""
    if inspect_database_file(app_config.database_path).state is not DatabaseFileState.OLDER:
        return
    process_ids = find_live_process_ids(app_config.process_run_dir)
    if process_ids:
        raise DatabaseError(
            f"the database was not migrated: paperwatch still runs in this home "
            f"({count_noun(len(process_ids), 'process', 'processes')}: {', '.join(map(str, process_ids))})",
            operator_hint="stop it first (Ctrl+C in `paperwatch run`, `docker compose down`, or stop the systemd units "
            "that docs/UPGRADING.md names), then run `paperwatch init` again",
        )


TIMEZONE_EXAMPLE_LINE = '# timezone = "Europe/Berlin"\n'


def with_detected_timezone_written_out(config_template_text: str) -> str:
    """The settings template with this machine's time zone as an explicit `[report] timezone` line. A new home then
    keeps its report day and spend periods whatever TZ a later command runs with. When the zone cannot be found, the
    template is returned unchanged (loading the settings then asks for the key)."""
    if TIMEZONE_EXAMPLE_LINE not in config_template_text:
        return config_template_text
    try:
        detected_zone_name = detect_machine_timezone_name()
    except ConfigurationError:
        return config_template_text
    return config_template_text.replace(
        TIMEZONE_EXAMPLE_LINE,
        "# Written by `paperwatch init` from this machine's time zone, so that a command run with another TZ in its\n"
        "# environment cannot shift the report day or the spend periods. Change it to follow another zone.\n"
        f"timezone = {json.dumps(detected_zone_name)}\n",
        1,
    )


def _embedding_model_is_missing(app_config: AppConfig) -> bool:
    """True when real screening is configured and a pinned file is absent (presence only; `doctor` checks hashes)."""
    screening = app_config.screening
    if screening.embedding_backend != "onnx":
        return False
    try:
        pinned_model = look_up_pinned_embedding_model(screening.embedding_model)
    except ConfigurationError:
        return False
    return any(not (app_config.embedding_model_dir / file.file_name).exists() for file in pinned_model.pinned_files)


def describe_next_steps(home_dir: Path, *, has_topics: bool = False, embedding_model_missing: bool = False) -> str:
    """The commands to run next. Before them, for a home without topics: the demo, for a newcomer who only wants to
    look, and how to add a topic. A home that has topics is most often one that was just updated."""
    command = f"paperwatch --home {shlex.quote(str(home_dir))}"
    topics_file = shlex.quote(str(home_dir / TOPICS_FILE_NAME))
    model_step = (
        f"  {command} embedder install        # download the screening model once (about 440 MB, hash-checked)\n"
        if embedding_model_missing
        else ""
    )
    first_steps = (
        "Just looking? `paperwatch demo` runs the whole pipeline on invented papers, offline, in about a minute, and "
        "touches none of this.\n"
        f"Next: add what you want to read about, either with\n"
        f'  {command} topic add KEY --question "..." --phrase "..."\n'
        f"or by editing {home_dir / TOPICS_FILE_NAME} (uncomment the example topic and edit it) and running\n"
        f"  {command} topic apply {topics_file}\n"
        f"then run:\n"
    )
    return (
        f"{'Next:\n' if has_topics else first_steps}"
        f"{model_step}"
        f"  {command} doctor                  # what is ready, and what to do about the rest\n"
        f"  {command} run --once              # collect, read the best papers, write today's report\n"
        f"  {command} run --dashboard         # keep it running every day, with the dashboard"
    )


def _import_topics_file_into_empty_database(database_path: Path, topics_file_path: Path) -> bool:
    """The database is the source of truth for topics. A database without any topic yet (a new home) takes the topics
    of topics.toml; later edits of the file change nothing until it is applied with `paperwatch topic apply`.
    True when the database has a topic afterwards."""
    topic_entries = read_topics_file(topics_file_path)  # validated even when not imported, so mistakes show early
    connection = open_initialized_database(database_path)
    try:
        if count_topics(connection):
            print(
                f"topics   kept the {count_noun(count_topics(connection), 'topic')} in the database "
                f"({topics_file_path.name} not read)"
            )
            return True
        changes = apply_topic_entries(connection, topic_entries, prune=False)
    finally:
        connection.close()
    if changes:
        print(f"topics   imported {count_noun(len(changes), 'topic')} from {topics_file_path}")
    else:
        print(f"topics   none yet ({topics_file_path} lists no [[topics]] entry)")
    return bool(changes)
