"""The SQLite database: its schema (`schema/`), connections and transactions (`database`), and one store per area.

Only this package runs SQL (tests/test_architecture.py enforces it). Every other package calls a store function.
A store module is named for its area (`catalog`, `jobs`, `reviews`, `model_calls`, `reports`, ...) and follows these
rules:

* Its functions are module-level. Each takes an open `sqlite3.Connection` first, then plain values or frozen
  dataclasses, and returns frozen dataclasses or plain values: never a cursor, and never a `sqlite3.Row`.
* A function that writes says "call inside a write transaction" in its docstring and opens none itself, unless
  opening the transaction is its documented purpose. A transaction never encloses a model call or a network request.
* A function's name says what it answers or does (`load_report_review_ids`, `mark_extracted_text_failed`), not how.
* Values are always bound parameters. Dynamic SQL interpolates only constants, column names from code, or `?` lists,
  and says so with `# noqa: S608` and the reason.
"""
