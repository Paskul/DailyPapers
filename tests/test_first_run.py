"""A newcomer's first minutes: `init` in an empty directory, what it says to do next, and `doctor` explaining every
failed check with what to do about it."""

from __future__ import annotations

import tomllib

from conftest import PaperwatchHome, find_unused_local_port


def test_init_in_an_empty_directory_makes_a_home_and_names_the_next_three_commands(tmp_path):
    home = PaperwatchHome(tmp_path / "new home")
    result = home.run_cli("init")
    assert result.exit_code == 0, result.stderr
    config_text = (home.home_dir / "config.toml").read_text()
    assert config_text.count("#") > 50 and tomllib.loads(config_text)  # commented, and valid
    assert "[[topics]]" in (home.home_dir / "topics.toml").read_text()  # the example topic to start from
    assert (home.home_dir / "state" / "paperwatch.sqlite3").exists()
    next_commands = [line.split("#")[0].strip() for line in result.stdout.splitlines() if "paperwatch --home" in line]
    quoted_home = f"'{home.home_dir.resolve()}'"  # the path has a space, so it is quoted for the shell
    assert next_commands == [
        f'paperwatch --home {quoted_home} topic add KEY --question "..." --phrase "..."',
        f"paperwatch --home {quoted_home} topic apply {quoted_home[:-1]}/topics.toml'",
        f"paperwatch --home {quoted_home} embedder install",  # a fresh home has no screening model yet
        f"paperwatch --home {quoted_home} doctor",
        f"paperwatch --home {quoted_home} run --once",
        f"paperwatch --home {quoted_home} run --dashboard",
    ]


def test_init_in_a_home_with_topics_as_after_an_update_does_not_ask_for_topics(initialized_home):
    added = initialized_home.run_cli("topic", "add", "monitors", "--question", "Q?", "--phrase", "runtime monitor")
    assert added.exit_code == 0, added.stderr
    result = initialized_home.run_cli("init")
    assert result.exit_code == 0, result.stderr
    assert "topics   kept the 1 topic in the database" in result.stdout
    next_commands = [
        line.split("#")[0].split()[3:] for line in result.stdout.splitlines() if "paperwatch --home" in line
    ]
    assert next_commands[-3:] == [["doctor"], ["run", "--once"], ["run", "--dashboard"]]
    assert "topic add" not in result.stdout and "topic apply" not in result.stdout
    assert "paperwatch demo" not in result.stdout


def test_doctor_follows_every_failed_check_with_one_hint_and_reports_the_extractor(initialized_home):
    initialized_home.replace_in_config(
        'base_url = "http://127.0.0.1:8080/v1"', f'base_url = "http://127.0.0.1:{find_unused_local_port()}/v1"'
    )
    initialized_home.replace_in_config('container_runtime = "podman"', 'container_runtime = "no-such-runtime"')
    result = initialized_home.run_cli("doctor")
    assert result.exit_code != 0  # no model server is running
    lines = result.stdout.splitlines()
    failed_line_numbers = [number for number, line in enumerate(lines) if line.startswith("FAIL")]
    assert failed_line_numbers
    for number in failed_line_numbers:
        assert lines[number + 1].strip().startswith("hint: "), lines[number : number + 2]
    [extractor_line] = [line for line in lines if " extractor " in line]
    assert extractor_line.startswith("WARN") and "no container runtime" in extractor_line


def test_init_writes_the_detected_time_zone_into_the_settings_so_a_later_tz_cannot_shift_the_report_day(
    tmp_path, monkeypatch
):
    from paperwatch.config import load_app_config
    from paperwatch.interfaces.cli.commands.init_command import run_init_command

    home_dir = tmp_path / "home"
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    assert run_init_command(home_dir) == 0
    written_settings = tomllib.loads((home_dir / "config.toml").read_text())
    assert written_settings["report"]["timezone"] == "Asia/Tokyo"
    monkeypatch.setenv("TZ", "UTC")  # another environment later
    assert load_app_config(home_dir).report.timezone == "Asia/Tokyo"


def test_a_settings_file_without_the_time_zone_key_still_follows_the_machine(tmp_path, monkeypatch):
    from paperwatch.config import load_app_config
    from paperwatch.interfaces.cli.commands.init_command import run_init_command

    monkeypatch.setenv("TZ", "Asia/Tokyo")
    run_init_command(tmp_path / "home")
    config_path = tmp_path / "home" / "config.toml"
    config_path.write_text(config_path.read_text().replace('timezone = "Asia/Tokyo"', "# no zone here"))
    monkeypatch.setenv("TZ", "Europe/Berlin")
    assert load_app_config(tmp_path / "home").report.timezone == "Europe/Berlin"
