"""Topics are data with a lifecycle: add, edit with revisions, pause, resume, archive, replace, priority, expiry,
phrases with an approval state, and reconciliation with a topics file."""

from __future__ import annotations

import tomllib
from datetime import date

import pytest
from conftest import (
    EXAMPLE_TOPIC_TOML,
    RECORDED_PAPER_FIXTURE,
    PaperwatchHome,
    apply_test_topics,
    open_test_database,
)

from paperwatch.core.errors import ConfigurationError, TopicChangeRejected
from paperwatch.core.topic_records import PhraseStatus, TopicStatus
from paperwatch.storage.topic_store import (
    load_topic,
    load_topic_queries,
    load_topic_revisions,
    load_topics,
    load_topics_by_key,
    load_unarchived_topic_by_key,
)
from paperwatch.topics.active_topics import load_active_topics
from paperwatch.topics.question_drift import reads_like_a_different_interest
from paperwatch.topics.topic_file import apply_topic_entries, export_topics_document, parse_topics_document
from paperwatch.topics.topic_operations import (
    CREATED_BY_COMMAND_LINE,
    TopicContent,
    add_operator_phrase,
    add_topic,
    approve_phrase,
    archive_topic,
    edit_topic,
    pause_expired_topics,
    pause_topic,
    propose_phrase,
    reject_phrase,
    replace_topic,
    resume_topic,
    retire_phrase,
    set_topic_expiry,
    set_topic_priority,
)

BY = CREATED_BY_COMMAND_LINE
ROBOT_QUESTION = "Can a runtime monitor reject a joint robot plan before it blocks a human exit?"
PROTEIN_QUESTION = "Which protein folding benchmarks measure generalization to unseen enzyme families?"


@pytest.fixture
def connection(tmp_path):
    database_connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    yield database_connection
    database_connection.close()


def add_robot_topic(connection, key: str = "team-safety"):
    return add_topic(
        connection,
        key,
        TopicContent(question=ROBOT_QUESTION, arxiv_categories=("cs.RO",)),
        public_queries=("multi-robot runtime assurance",),
        created_by=BY,
    )


def active_topic(connection, key: str):
    return next(topic for topic in load_active_topics(connection) if topic.topic_key == key)


def test_a_topic_goes_through_its_full_lifecycle_and_every_change_is_a_revision(connection):
    added = add_robot_topic(connection)
    assert added.topic_id.startswith("tpc_") and added.topic_id != "team-safety"
    first = active_topic(connection, "team-safety")
    assert (first.revision, first.question, first.public_queries) == (
        1,
        ROBOT_QUESTION,
        ("multi-robot runtime assurance",),
    )

    edited = edit_topic(connection, "team-safety", question=ROBOT_QUESTION + " In warehouses.", created_by=BY)
    assert edited.relevance_changed
    assert active_topic(connection, "team-safety").relevance_sha256 != first.relevance_sha256

    pause_topic(connection, "team-safety", created_by=BY)
    assert load_active_topics(connection) == ()
    resume_topic(connection, "team-safety", created_by=BY)
    set_topic_priority(connection, "team-safety", 2.5, created_by=BY)
    set_topic_expiry(connection, "team-safety", "2099-01-31", created_by=BY)
    assert active_topic(connection, "team-safety").priority == 2.5

    archive_topic(connection, "team-safety", created_by=BY)
    assert load_active_topics(connection) == ()
    archived = load_topic(connection, added.topic_id)
    assert archived is not None and archived.status == TopicStatus.ARCHIVED and archived.archived_at
    notes = [revision.change_note for revision in load_topic_revisions(connection, added.topic_id)]
    assert len(notes) == archived.current_revision == 7
    assert notes[0] == "added" and notes[-1] == "archived" and "priority 1 -> 2.5" in notes
    # The history stays readable, and the key is free again.
    assert load_unarchived_topic_by_key(connection, "team-safety") is None
    add_robot_topic(connection)


def test_an_edit_that_changes_nothing_writes_no_revision(connection):
    added = add_robot_topic(connection)
    unchanged = edit_topic(connection, "team-safety", question=ROBOT_QUESTION, created_by=BY)
    assert not unchanged.changed
    assert len(load_topic_revisions(connection, added.topic_id)) == 1


def test_search_only_inputs_do_not_change_relevance_but_the_question_does(connection):
    add_robot_topic(connection)
    before = active_topic(connection, "team-safety").relevance_sha256
    category_edit = edit_topic(connection, "team-safety", arxiv_categories=("cs.RO", "cs.MA"), created_by=BY)
    add_operator_phrase(connection, "team-safety", "plan monitoring", decided_by=BY)
    assert not category_edit.relevance_changed
    assert active_topic(connection, "team-safety").relevance_sha256 == before
    edit_topic(connection, "team-safety", question="A different robot question about exits?", created_by=BY)
    assert active_topic(connection, "team-safety").relevance_sha256 != before


def test_for_a_topic_without_a_question_its_approved_phrases_define_relevance(connection):
    add_topic(connection, "phrases-only", TopicContent(), public_queries=("swarm robotics",), created_by=BY)
    before = active_topic(connection, "phrases-only").relevance_sha256
    assert add_operator_phrase(connection, "phrases-only", "robot swarms", decided_by=BY).relevance_changed
    assert active_topic(connection, "phrases-only").relevance_sha256 != before


def test_replace_archives_the_old_topic_keeps_its_history_and_reuses_the_key_without_its_data(connection):
    old = add_robot_topic(connection)
    add_operator_phrase(connection, "team-safety", "plan monitoring", decided_by=BY)
    replacement = replace_topic(
        connection,
        "team-safety",
        TopicContent(question=PROTEIN_QUESTION, arxiv_categories=("q-bio.BM",)),
        public_queries=("enzyme family generalization",),
        created_by=BY,
    )
    assert replacement.topic_id != old.topic_id and replacement.topic_key == "team-safety"
    new_topic = load_topic(connection, replacement.topic_id)
    old_topic = load_topic(connection, old.topic_id)
    assert new_topic is not None and old_topic is not None
    assert new_topic.replaces_topic_id == old.topic_id and new_topic.status == TopicStatus.ACTIVE
    assert old_topic.status == TopicStatus.ARCHIVED
    # Nothing of the old topic is carried over: not its phrases, not its revisions.
    assert active_topic(connection, "team-safety").public_queries == ("enzyme family generalization",)
    assert len(load_topic_revisions(connection, replacement.topic_id)) == 1
    assert [query.phrase for query in load_topic_queries(connection, old.topic_id)] == [
        "multi-robot runtime assurance",
        "plan monitoring",
    ]
    assert [topic.topic_id for topic in load_topics_by_key(connection, "team-safety")] == [
        old.topic_id,
        replacement.topic_id,
    ]
    assert "replaced by a new topic" in load_topic_revisions(connection, old.topic_id)[-1].change_note


def test_a_key_names_one_unarchived_topic_at_a_time(connection):
    add_robot_topic(connection)
    with pytest.raises(TopicChangeRejected, match="already exists"):
        add_robot_topic(connection)
    pause_topic(connection, "team-safety", created_by=BY)
    with pytest.raises(TopicChangeRejected, match="already exists"):
        add_robot_topic(connection)


def test_phrases_follow_their_state_machine_and_only_approved_ones_are_loaded(connection):
    add_robot_topic(connection)
    propose_phrase(connection, "team-safety", "human exit blocking", suggested_by="test", suggestion_reason="seen")
    assert active_topic(connection, "team-safety").public_queries == ("multi-robot runtime assurance",)
    with pytest.raises(TopicChangeRejected, match="cannot become retired"):
        retire_phrase(connection, "team-safety", "human exit blocking", decided_by=BY)
    approve_phrase(connection, "team-safety", "Human  exit blocking", decided_by=BY)  # case and spaces ignored
    retire_phrase(connection, "team-safety", "multi-robot runtime assurance", decided_by=BY)
    assert active_topic(connection, "team-safety").public_queries == ("human exit blocking",)
    with pytest.raises(TopicChangeRejected, match="cannot become rejected"):
        reject_phrase(connection, "team-safety", "human exit blocking", decided_by=BY)
    # Approving a retired phrase brings back the same row (and so the same search progress).
    approve_phrase(connection, "team-safety", "multi-robot runtime assurance", decided_by=BY)
    topic_id = active_topic(connection, "team-safety").topic_id
    statuses = {query.phrase: query.status for query in load_topic_queries(connection, topic_id)}
    assert statuses == {
        "multi-robot runtime assurance": PhraseStatus.APPROVED,
        "human exit blocking": PhraseStatus.APPROVED,
    }
    propose_phrase(connection, "team-safety", "evacuation", suggested_by="test", suggestion_reason="seen")
    reject_phrase(connection, "team-safety", "evacuation", decided_by=BY)
    with pytest.raises(TopicChangeRejected, match="has no phrase"):
        approve_phrase(connection, "team-safety", "never added", decided_by=BY)


@pytest.mark.parametrize(
    ("key", "content", "phrases", "message"),
    [
        ("Bad Key", TopicContent(), (), "must match"),
        ("ok", TopicContent(arxiv_categories=("not a category",)), (), "not an arXiv category"),
        ("ok", TopicContent(zotero_collections=("short",)), (), "Zotero collection key"),
        ("ok", TopicContent(csl_json_files=("bad\npath",)), (), "CSL JSON file path"),
        ("ok", TopicContent(), ("two\nlines",), "printable characters on one line"),
        ("ok", TopicContent(), ("x" * 201,), "1-200"),
    ],
)
def test_validation_keeps_the_rules_for_keys_phrases_categories_and_seed_sources(
    connection, key, content, phrases, message
):
    with pytest.raises(TopicChangeRejected, match=message):
        add_topic(connection, key, content, public_queries=phrases, created_by=BY)
    assert load_topics(connection) == []


def test_an_edit_into_a_different_interest_warns_and_names_replace_but_is_made(connection):
    add_robot_topic(connection)
    change = edit_topic(connection, "team-safety", question=PROTEIN_QUESTION, created_by=BY)
    assert change.changed and len(change.warnings) == 1 and "topic replace team-safety" in change.warnings[0]
    assert active_topic(connection, "team-safety").question == PROTEIN_QUESTION
    small_change = edit_topic(connection, "team-safety", question=PROTEIN_QUESTION + " Also kinases.", created_by=BY)
    assert small_change.warnings == ()
    assert not reads_like_a_different_interest(ROBOT_QUESTION, ROBOT_QUESTION.replace("joint", "shared"))


def test_a_topic_past_its_expiry_date_is_paused_with_a_note_and_resumes_only_with_a_new_date(connection):
    added = add_robot_topic(connection)
    set_topic_expiry(connection, "team-safety", "2026-03-31", created_by=BY)
    assert pause_expired_topics(connection, date(2026, 3, 31)) == []  # the expiry day itself is still active
    paused = pause_expired_topics(connection, date(2026, 4, 1))
    assert [change.topic_key for change in paused] == ["team-safety"]
    assert load_active_topics(connection) == ()
    last_revision = load_topic_revisions(connection, added.topic_id)[-1]
    assert "expiry date 2026-03-31 has passed" in last_revision.change_note and last_revision.created_by == "pipeline"
    with pytest.raises(TopicChangeRejected, match="expired on 2026-03-31"):
        resume_topic(connection, "team-safety", created_by=BY)
    set_topic_expiry(connection, "team-safety", None, created_by=BY)
    resume_topic(connection, "team-safety", created_by=BY)
    assert pause_expired_topics(connection, date(2026, 4, 2)) == []
    assert [topic.topic_key for topic in load_active_topics(connection)] == ["team-safety"]


TWO_TOPICS = """
[[topics]]
id = "team-safety"
question = "Can a runtime monitor reject a joint robot plan before it blocks a human exit?"
public_queries = ["multi-robot runtime assurance", "plan monitoring"]
arxiv_categories = ["cs.RO"]

[[topics]]
id = "proteins"
question = "Which protein folding benchmarks measure generalization to unseen enzyme families?"
arxiv_categories = ["q-bio.BM"]
priority = 2
"""


def test_applying_a_file_adds_edits_and_retires_phrases_but_archives_only_with_prune(connection):
    assert [change.topic_key for change in apply_test_topics(connection, TWO_TOPICS, prune=False)] == [
        "team-safety",
        "proteins",
    ]
    assert apply_test_topics(connection, TWO_TOPICS, prune=False) == []  # applying again changes nothing
    edited_file = """
[[topics]]
id = "team-safety"
question = "Can a runtime monitor reject a joint robot plan before it blocks a fire exit?"
public_queries = ["multi-robot runtime assurance", "fire exit planning"]
arxiv_categories = ["cs.RO"]
"""
    summaries = [change.summary for change in apply_test_topics(connection, edited_file, prune=False)]
    assert any("revision 2 (question changed)" in summary for summary in summaries)
    assert any("'fire exit planning' approved" in summary for summary in summaries)
    assert any("'plan monitoring' approved -> retired" in summary for summary in summaries)
    assert {topic.topic_key for topic in load_active_topics(connection)} == {"team-safety", "proteins"}

    pruned = apply_test_topics(connection, edited_file, prune=True)
    assert [change.summary for change in pruned] == ["topic proteins: active -> archived"]
    assert [topic.topic_key for topic in load_active_topics(connection)] == ["team-safety"]


def test_export_writes_a_file_that_applies_back_without_any_change(connection):
    apply_test_topics(connection, TWO_TOPICS)
    set_topic_expiry(connection, "proteins", "2099-12-31", created_by=BY)
    add_topic(
        connection,
        "odd-text",
        TopicContent(question='A "quoted" question with a backslash \\ and ünïcödé and a tab\t.'),
        public_queries=("phrase with 'quotes'",),
        created_by=BY,
    )
    pause_topic(connection, "odd-text", created_by=BY)
    exported = export_topics_document(connection)
    entries = parse_topics_document(tomllib.loads(exported), "export")
    assert [entry.topic_key for entry in entries] == ["team-safety", "proteins", "odd-text"]
    assert apply_topic_entries(connection, entries, prune=True) == []
    assert export_topics_document(connection) == exported


def test_a_topics_file_with_an_invalid_entry_is_refused_before_anything_is_written(connection):
    bad_file = TWO_TOPICS + '\n[[topics]]\nid = "bad"\narxiv_categories = ["no category"]\n'
    with pytest.raises(ConfigurationError, match="not an arXiv category"):
        apply_test_topics(connection, bad_file)
    assert load_topics(connection) == []


def test_init_imports_the_topics_file_only_into_a_database_without_topics(tmp_path):
    home = PaperwatchHome(tmp_path / "home")
    home.home_dir.mkdir()
    (home.home_dir / "topics.toml").write_text(EXAMPLE_TOPIC_TOML)
    first_init = home.run_cli("init")
    assert first_init.exit_code == 0, first_init.stderr
    assert "imported 1 topic" in first_init.stdout
    (home.home_dir / "topics.toml").write_text(TWO_TOPICS.replace('"team-safety"', '"other"'))
    second_init = home.run_cli("init")
    assert second_init.exit_code == 0 and "kept the 1 topic in the database" in second_init.stdout
    assert [row["topic_key"] for row in home.query("SELECT topic_key FROM topics")] == ["team-safety"]


def test_the_daily_commands_never_read_topics_toml(tmp_path):
    home = PaperwatchHome(tmp_path / "home")
    home.home_dir.mkdir()
    (home.home_dir / "topics.toml").write_text(EXAMPLE_TOPIC_TOML)
    assert home.run_cli("init").exit_code == 0
    home.use_fake_model()
    (home.home_dir / "topics.toml").write_text("this is [not valid TOML")
    collect_result = home.run_cli("collect", "--fixture", str(RECORDED_PAPER_FIXTURE))
    assert collect_result.exit_code == 0, collect_result.stderr
    assert "Topic team-safety: keywords" in collect_result.stdout
    status_result = home.run_cli("status", "--all")
    assert status_result.exit_code == 0 and "team-safety (active, revision 1, priority 1)" in status_result.stdout


def test_applying_a_topics_file_is_all_or_nothing(connection, monkeypatch):
    import paperwatch.topics.topic_file as topic_file_module

    apply_test_topics(connection, TWO_TOPICS)
    revisions_before = {topic.topic_key: topic.current_revision for topic in load_topics(connection)}
    changed_file = '\n[[topics]]\nid = "third"\nquestion = "A third question?"\n' + TWO_TOPICS.replace(
        ROBOT_QUESTION, "A rewritten question about robot plans near exits?"
    )

    def refuse_priority(*arguments, **keywords):
        raise TopicChangeRejected("refused for the test")

    monkeypatch.setattr(topic_file_module, "set_topic_priority", refuse_priority)
    with pytest.raises(TopicChangeRejected):
        apply_test_topics(connection, changed_file)  # the proteins entry sets a priority, which is refused
    assert {topic.topic_key: topic.current_revision for topic in load_topics(connection)} == revisions_before
    assert load_unarchived_topic_by_key(connection, "third") is None  # added earlier in the file, rolled back
    assert not connection.in_transaction
