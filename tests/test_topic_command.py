"""`paperwatch topic`: the command line for the topic lifecycle. Output is plain and states what changed."""

from __future__ import annotations

import stat
import tomllib

from paperwatch.interfaces.cli.main import NO_NETWORK_COMMAND_NAMES

ROBOT_QUESTION = "Can a runtime monitor reject a joint robot plan before it blocks a human exit?"
PROTEIN_QUESTION = "Which protein folding benchmarks measure generalization to unseen enzyme families?"


def run_ok(home, *arguments: str) -> str:
    result = home.run_cli("topic", *arguments)
    assert result.exit_code == 0, result.stderr
    return result.stdout


def test_the_topic_command_runs_under_the_no_network_policy():
    assert "topic" in NO_NETWORK_COMMAND_NAMES


def test_the_command_line_drives_the_whole_lifecycle_and_says_what_changed(initialized_home):
    home = initialized_home
    added = run_ok(
        home,
        "add",
        "team-safety",
        "--question",
        ROBOT_QUESTION,
        "--phrase",
        "multi-robot runtime assurance",
        "--category",
        "cs.RO",
    )
    assert "added topic team-safety (a question, 1 phrase, 1 arXiv category, 0 seed sources)" in added
    assert "nothing changed" in run_ok(home, "edit", "team-safety", "--question", ROBOT_QUESTION)

    edited = run_ok(home, "edit", "team-safety", "--question", PROTEIN_QUESTION, "--note", "new direction")
    assert "edited topic team-safety: revision 2 (question changed)" in edited
    assert "warning:" in edited and "paperwatch topic replace team-safety" in edited
    assert "the next collect rescores candidates for team-safety" in edited

    assert "phrase 'robot exits' approved" in run_ok(home, "phrase", "add", "team-safety", "robot exits")
    assert "approved -> retired" in run_ok(home, "phrase", "retire", "team-safety", "robot exits")
    assert "active -> paused" in run_ok(home, "pause", "team-safety")
    assert "paused -> active" in run_ok(home, "resume", "team-safety")
    assert "priority 1 -> 2" in run_ok(home, "priority", "team-safety", "2")
    assert "expires after 2099-12-31" in run_ok(home, "expire", "team-safety", "2099-12-31")
    assert "expires after none" in run_ok(home, "expire", "team-safety", "none")

    listed = run_ok(home, "list")
    assert listed.startswith("team-safety  active  revision 7  priority 2  1 approved phrase")
    shown = run_ok(home, "show", "team-safety")
    assert f"question (private): {PROTEIN_QUESTION}" in shown
    assert "[retired] robot exits" in shown and "[approved] multi-robot runtime assurance" in shown
    assert "2  " in shown and "by cli: new direction" in shown

    replaced = run_ok(home, "replace", "team-safety", "--question", ROBOT_QUESTION, "--phrase", "exit blocking")
    assert "replaced topic team-safety: the old topic is archived" in replaced
    assert run_ok(home, "list").count("team-safety") == 1
    assert run_ok(home, "list", "--all").count("team-safety") == 2
    shown_after_replace = run_ok(home, "show", "team-safety")
    assert "team-safety (archived, revision 8" in shown_after_replace
    assert "team-safety (active, revision 1" in shown_after_replace and "replaces: team-safety" in shown_after_replace

    assert "active -> archived" in run_ok(home, "archive", "team-safety")
    assert run_ok(home, "list").startswith("no topics")


def test_a_refused_change_exits_with_the_topics_component_and_changes_nothing(initialized_home):
    result = initialized_home.run_cli("topic", "add", "bad", "--category", "not a category")
    assert result.exit_code == 2 and "[topics]" in result.stderr and "not an arXiv category" in result.stderr
    missing = initialized_home.run_cli("topic", "pause", "never-added")
    assert missing.exit_code == 2 and "paperwatch topic list" in missing.stderr
    assert initialized_home.query("SELECT COUNT(*) AS n FROM topics")[0]["n"] == 0


def test_apply_and_export_round_trip_through_the_command_line(initialized_home, tmp_path):
    home = initialized_home
    topics_file = tmp_path / "topics.toml"
    topics_file.write_text(f"""
[[topics]]
id = "team-safety"
question = "{ROBOT_QUESTION}"
public_queries = ["multi-robot runtime assurance"]
arxiv_categories = ["cs.RO"]

[[topics]]
id = "proteins"
question = "{PROTEIN_QUESTION}"
arxiv_categories = ["q-bio.BM"]
""")
    applied = run_ok(home, "apply", str(topics_file))
    assert "added topic team-safety" in applied and "added topic proteins" in applied
    assert run_ok(home, "apply", str(topics_file)).strip() == "nothing changed"

    export_path = tmp_path / "exported.toml"
    assert "exported 2 topics" in run_ok(home, "export", str(export_path))
    assert stat.S_IMODE(export_path.stat().st_mode) == 0o600  # it holds the private questions
    assert [entry["id"] for entry in tomllib.loads(export_path.read_text())["topics"]] == ["team-safety", "proteins"]
    assert run_ok(home, "export") == export_path.read_text()

    topics_file.write_text(topics_file.read_text().split('[[topics]]\nid = "proteins"')[0])
    assert run_ok(home, "apply", str(topics_file)).strip() == "nothing changed"  # without --prune nothing is archived
    assert "topic proteins: active -> archived" in run_ok(home, "apply", str(topics_file), "--prune")


def test_example_papers_are_named_by_identifier_shown_by_show_and_exported(initialized_home, tmp_path):
    home = initialized_home
    added = run_ok(
        home,
        "add",
        "team-safety",
        "--question",
        ROBOT_QUESTION,
        "--category",
        "cs.RO",
        "--example",
        "arXiv:2401.04242v3",
    )
    assert "example paper arxiv:2401.04242 added" in added  # canonical, without the version
    assert "example paper doi:10.1234/abc added" in run_ok(home, "example", "add", "team-safety", "doi:10.1234/ABC")
    shown = run_ok(home, "show", "team-safety")
    assert "example papers: 2 named, 0 usable as seeds (private)" in shown
    assert "arxiv:2401.04242: not in the catalog yet; it becomes a seed when a public route finds it" in shown

    refused = home.run_cli("topic", "example", "add", "team-safety", "pmid:12345")
    assert refused.exit_code == 2 and "must be 'arxiv:<id>' or 'doi:<doi>'" in refused.stderr

    exported = run_ok(home, "export")
    assert tomllib.loads(exported)["topics"][0]["example_papers"] == ["arxiv:2401.04242", "doi:10.1234/abc"]
    assert "example paper doi:10.1234/abc removed" in run_ok(
        home, "example", "remove", "team-safety", "doi:10.1234/abc"
    )
    topics_file = tmp_path / "topics.toml"
    topics_file.write_text(exported)
    applied = run_ok(home, "apply", str(topics_file))
    assert "example paper doi:10.1234/abc added" in applied
