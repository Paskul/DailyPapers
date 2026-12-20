"""`paperwatch run`: the daily schedule without systemd. `due_runs` decides what is due (a pure function),
`supervisor` starts and watches the commands as child processes, `child_logs` keeps their output, and
`scheduler_run` wires them to a home's settings and database. For `run --once`, `once_terminal_view` condenses the
children's lines for the terminal and `once_run_summary` writes the closing summary."""
