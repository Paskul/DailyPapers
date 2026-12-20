"""The package layers of docs/ARCHITECTURE.md, checked by parsing every module under src/paperwatch.

Each failure names the importing module, the imported module, and the rule it breaks, so a violation can be
fixed without reading this file. Every import statement counts, including ones inside functions and under
`if TYPE_CHECKING:`. The SQL rule likewise counts every `.execute(`, `.executemany(` and `.executescript(` call.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "src" / "paperwatch"

# Top layer first. Packages in one set share a layer and must not import each other.
LAYERS: tuple[frozenset[str], ...] = (
    frozenset({"interfaces.cli"}),
    frozenset({"interfaces.dashboard", "deployment"}),
    frozenset({"app"}),
    frozenset({"pipeline"}),
    frozenset({"rendering"}),
    frozenset({"roles"}),
    frozenset({"topics"}),
    frozenset({"models", "providers"}),
    frozenset({"storage"}),
    frozenset({"config"}),
    frozenset({"security"}),
    frozenset({"core"}),
)

PIPELINE_STAGES = frozenset({"discovery", "screening", "fulltext", "reading", "comparisons", "reporting", "evaluation"})

# Stage -> the stages it may import. Every edge needs a reason; shared pieces belong in a lower layer instead.
ALLOWED_STAGE_IMPORTS: dict[str, frozenset[str]] = {
    # Reference discovery reads the bibliography and citation contexts out of a reviewed paper's extracted text.
    "discovery": frozenset({"fulltext"}),
    "screening": frozenset(),
    "fulltext": frozenset(),
    # A reading plans and reads the passages the fulltext stage cut from the verified extracted text.
    "reading": frozenset({"fulltext"}),
    # A comparison pairs a new review with the comparable reviews that reading's anchor ranking finds.
    "comparisons": frozenset({"reading"}),
    "reporting": frozenset(),
    # The ranking benchmark scores papers with the screening stage's own functions, so that it measures the ranker
    # `collect` runs and not a copy of it.
    "evaluation": frozenset({"screening"}),
}

NETWORK_LIBRARIES = frozenset({"httpx", "socket", "ssl", "http.client", "urllib.request", "requests", "anthropic"})
NETWORK_PACKAGES = frozenset({"providers", "models"})
# Module (relative to paperwatch, dotted) -> why it may import a network library outside providers and models.
NETWORK_LIBRARY_EXCEPTIONS: dict[str, str] = {
    "security.egress_guard": "wraps socket connect and resolve calls to enforce the process's egress policy",
    "interfaces.dashboard.dashboard_server": "binds the dashboard's listening socket; it never connects out",
    "interfaces.cli.commands.access_check_command": "probes that the operating system blocks connections the "
    "component must not make; it runs without an egress guard on purpose and sends no data",
}

SQL_PACKAGE = "storage"
SQL_CALL_NAMES = frozenset({"execute", "executemany", "executescript"})


@dataclass(frozen=True)
class ImportEdge:
    """One `paperwatch.*` or third-party import found in a module."""

    importer: str
    imported: str
    line: int


def _module_name(path: Path) -> str:
    relative = path.relative_to(PACKAGE_ROOT).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _is_package(path: Path) -> bool:
    return path.name == "__init__.py"


def _resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str:
    base = module.split(".") if module else []
    if not is_package:
        base = base[:-1]
    if level > 1:
        base = base[: len(base) - (level - 1)]
    return ".".join([*base, *([target] if target else [])])


def _imports_of(path: Path, module: str) -> list[ImportEdge]:
    """Every module that `path` (the module named `module`) imports, as written, relative imports made absolute."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    edges: list[ImportEdge] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                edges.append(ImportEdge(module, alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _resolve_relative(module, _is_package(path), node.level, node.module)
                edges.append(ImportEdge(module, "paperwatch." + base if base else "paperwatch", node.lineno))
                continue
            assert node.module is not None
            edges.append(ImportEdge(module, node.module, node.lineno))
            # `from paperwatch.storage import catalog` imports the submodule too.
            if node.module == "paperwatch" or node.module.startswith("paperwatch."):
                for alias in node.names:
                    edges.append(ImportEdge(module, f"{node.module}.{alias.name}", node.lineno))
    return edges


def _all_modules() -> dict[str, Path]:
    return {_module_name(path): path for path in sorted(PACKAGE_ROOT.rglob("*.py"))}


def _layer_package(module: str) -> str | None:
    """The entry of LAYERS that owns `module` (a name relative to paperwatch), or None."""
    owners = [package for layer in LAYERS for package in layer if module == package or module.startswith(package + ".")]
    return max(owners, key=len) if owners else None


def _layer_index(package: str) -> int:
    for index, layer in enumerate(LAYERS):
        if package in layer:
            return index
    raise KeyError(package)


def _paperwatch_edges() -> list[ImportEdge]:
    """Imports of paperwatch modules, with the imported name made relative to paperwatch ('' for the root)."""
    modules = _all_modules()
    edges: list[ImportEdge] = []
    for module, path in modules.items():
        for edge in _imports_of(path, module):
            if edge.imported == "paperwatch":
                edges.append(ImportEdge(edge.importer, "", edge.line))
            elif edge.imported.startswith("paperwatch."):
                imported = edge.imported.removeprefix("paperwatch.")
                # `from paperwatch.x import name` also yields `x.name`, which is not a module when `name` is a symbol.
                if imported not in modules and imported.rsplit(".", 1)[0] in modules:
                    continue
                edges.append(ImportEdge(edge.importer, imported, edge.line))
    return edges


def _location(edge: ImportEdge) -> str:
    return f"paperwatch.{edge.importer} (line {edge.line}) imports paperwatch.{edge.imported}"


def _is_container_of_layer_packages(module: str) -> bool:
    """True for a package such as `interfaces` that only groups packages which are on layers themselves."""
    return any(package.startswith(module + ".") for layer in LAYERS for package in layer)


def test_the_import_scan_sees_imports_inside_functions_and_type_checking_blocks(tmp_path: Path) -> None:
    module_path = tmp_path / "example.py"
    module_path.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from paperwatch.app.context import AppContext\n"
        "def build() -> None:\n"
        "    import socket\n"
        "    from paperwatch.storage import catalog\n",
        encoding="utf-8",
    )
    imported = {edge.imported for edge in _imports_of(module_path, "storage.example")}
    assert {"paperwatch.app.context", "socket", "paperwatch.storage", "paperwatch.storage.catalog"} <= imported


def test_every_package_is_on_a_layer() -> None:
    unplaced = sorted(
        {
            module
            for module in _all_modules()
            if module not in ("", "__main__")
            and _layer_package(module) is None
            and not _is_container_of_layer_packages(module)
        }
    )
    assert not unplaced, (
        "These modules belong to no package in LAYERS of tests/test_architecture.py; put the package on a layer "
        "(and in docs/ARCHITECTURE.md): " + ", ".join(f"paperwatch.{module}" for module in unplaced)
    )


def test_modules_import_only_their_own_package_or_lower_layers() -> None:
    violations: list[str] = []
    for edge in _paperwatch_edges():
        if edge.importer == "":
            violations.append(f"{_location(edge)}: paperwatch/__init__.py must import nothing from paperwatch")
            continue
        if edge.importer == "__main__":
            if edge.imported != "interfaces.cli" and not edge.imported.startswith("interfaces.cli."):
                violations.append(f"{_location(edge)}: paperwatch/__main__.py may import only the CLI")
            continue
        importer_package = _layer_package(edge.importer)
        imported_package = _layer_package(edge.imported)
        if edge.imported == "":
            continue  # the root package holds only the version and imports nothing, so any layer may read it
        if edge.imported == "__main__":
            violations.append(f"{_location(edge)}: nothing may import paperwatch.__main__")
            continue
        if importer_package is None or imported_package is None:
            if _is_container_of_layer_packages(edge.importer) or _is_container_of_layer_packages(edge.imported):
                violations.append(
                    f"{_location(edge)}: a package that only groups layers imports and is imported by nothing"
                )
            continue  # anything else is reported by test_every_package_is_on_a_layer
        if importer_package == imported_package:
            continue
        importer_layer = _layer_index(importer_package)
        imported_layer = _layer_index(imported_package)
        if imported_layer < importer_layer:
            violations.append(
                f"{_location(edge)}: layer rule, {importer_package} may not import the higher layer {imported_package}"
            )
        elif imported_layer == importer_layer:
            violations.append(
                f"{_location(edge)}: layer rule, {importer_package} and {imported_package} share a layer and must "
                "not import each other"
            )
    assert not violations, "\n".join(sorted(violations))


def _pipeline_stage(module: str) -> str | None:
    parts = module.split(".")
    if len(parts) >= 3 and parts[0] == "pipeline" and parts[1] in PIPELINE_STAGES:
        return parts[1]
    return None


def _is_pipeline_shared_module(module: str) -> bool:
    parts = module.split(".")
    return parts[0] == "pipeline" and _pipeline_stage(module) is None and module != "pipeline"


def test_pipeline_stages_import_each_other_only_along_allowed_edges() -> None:
    violations: list[str] = []
    for edge in _paperwatch_edges():
        importer_stage = _pipeline_stage(edge.importer)
        imported_stage = _pipeline_stage(edge.imported) or (
            edge.imported.split(".")[1]
            if edge.imported.startswith("pipeline.") and edge.imported.split(".")[1] in PIPELINE_STAGES
            else None
        )
        if _is_pipeline_shared_module(edge.importer) and imported_stage is not None:
            violations.append(
                f"{_location(edge)}: stage rule, modules directly in pipeline/ are shared by every stage and must "
                "not import a stage"
            )
        if importer_stage is None or imported_stage is None or importer_stage == imported_stage:
            continue
        if imported_stage not in ALLOWED_STAGE_IMPORTS.get(importer_stage, frozenset()):
            violations.append(
                f"{_location(edge)}: stage rule, {importer_stage} may not import {imported_stage}; move the shared "
                "piece to a lower layer or add the edge with its reason to ALLOWED_STAGE_IMPORTS"
            )
    assert not violations, "\n".join(sorted(violations))


def test_allowed_stage_imports_name_only_stages_and_form_no_cycle() -> None:
    assert set(ALLOWED_STAGE_IMPORTS) == PIPELINE_STAGES
    for stage, targets in ALLOWED_STAGE_IMPORTS.items():
        assert targets <= PIPELINE_STAGES, f"ALLOWED_STAGE_IMPORTS[{stage!r}] names an unknown stage"
        assert stage not in targets, f"ALLOWED_STAGE_IMPORTS[{stage!r}] lists the stage itself"

    visiting: list[str] = []
    finished: set[str] = set()

    def visit(stage: str) -> None:
        if stage in finished:
            return
        assert stage not in visiting, "ALLOWED_STAGE_IMPORTS has a cycle: " + " -> ".join([*visiting, stage])
        visiting.append(stage)
        for target in sorted(ALLOWED_STAGE_IMPORTS[stage]):
            visit(target)
        visiting.pop()
        finished.add(stage)

    for stage in sorted(ALLOWED_STAGE_IMPORTS):
        visit(stage)


def _is_network_library(imported: str) -> bool:
    return any(imported == library or imported.startswith(library + ".") for library in NETWORK_LIBRARIES)


def test_network_libraries_are_imported_only_by_providers_and_models() -> None:
    violations: list[str] = []
    for module, path in _all_modules().items():
        for edge in _imports_of(path, module):
            if not _is_network_library(edge.imported):
                continue
            package = edge.importer.split(".")[0]
            if package in NETWORK_PACKAGES or edge.importer in NETWORK_LIBRARY_EXCEPTIONS:
                continue
            violations.append(
                f"paperwatch.{edge.importer} (line {edge.line}) imports {edge.imported}: network rule, only "
                "providers and models may import a network library (exceptions with a reason go in "
                "NETWORK_LIBRARY_EXCEPTIONS)"
            )
    assert not violations, "\n".join(sorted(violations))


def test_network_library_exceptions_name_existing_modules() -> None:
    modules = _all_modules()
    for module, reason in NETWORK_LIBRARY_EXCEPTIONS.items():
        assert module in modules, f"NETWORK_LIBRARY_EXCEPTIONS names paperwatch.{module}, which does not exist"
        assert reason.strip(), f"NETWORK_LIBRARY_EXCEPTIONS[{module!r}] needs a reason"


def _sql_call_lines(path: Path) -> list[int]:
    """Lines of every `.execute(`, `.executemany(` and `.executescript(` call in the module at `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in SQL_CALL_NAMES
    )


def test_the_sql_scan_sees_every_kind_of_statement_call(tmp_path: Path) -> None:
    module_path = tmp_path / "example.py"
    module_path.write_text(
        "def store(connection, rows):\n"
        "    connection.execute('SELECT 1')\n"
        "    connection.executemany('INSERT INTO t VALUES (?)', rows)\n"
        "    def inner():\n"
        "        return connection.cursor().executescript('PRAGMA user_version = 1;')\n"
        "    execute = print\n"
        "    execute('not a method call')\n",
        encoding="utf-8",
    )
    assert _sql_call_lines(module_path) == [2, 3, 5]


def test_only_storage_runs_sql() -> None:
    modules_running_sql: dict[str, list[int]] = {}
    for module, path in _all_modules().items():
        if module.split(".")[0] == SQL_PACKAGE:
            continue
        lines = _sql_call_lines(path)
        if lines:
            modules_running_sql[path.relative_to(PACKAGE_ROOT).as_posix()] = lines
    assert not modules_running_sql, (
        "SQL rule, only modules under src/paperwatch/storage/ may run SQL; move these statements into a store "
        "function:\n"
        + "\n".join(
            f"  paperwatch/{module} (lines {', '.join(map(str, lines))})"
            for module, lines in sorted(modules_running_sql.items())
        )
    )


# Packages that may handle the whole configuration: the composition root and the programs around it. Every other
# package takes the settings section it needs, single values, or a small input type built by `app`.
WHOLE_CONFIGURATION_PACKAGES = frozenset({"app", "interfaces", "deployment", "config"})
WHOLE_CONFIGURATION_NAMES = frozenset({"AppConfig", "app_config", "load_app_config"})
WHOLE_CONFIGURATION_MODULE = "paperwatch.config.app_config"


def _whole_configuration_mentions(path: Path, module: str) -> list[tuple[int, str]]:
    """(line, name) of every import of the configuration aggregate and every name, attribute, parameter or string
    annotation that mentions it in the module at `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    mentions: list[tuple[int, str]] = []
    for edge in _imports_of(path, module):
        if edge.imported == WHOLE_CONFIGURATION_MODULE or edge.imported.startswith(WHOLE_CONFIGURATION_MODULE + "."):
            mentions.append((edge.line, edge.imported))
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.arg):
            names = [node.arg]
        elif isinstance(node, ast.alias):
            names = [node.name.rsplit(".", 1)[-1], *([node.asname] if node.asname else [])]
        elif isinstance(node, ast.keyword) and node.arg is not None:
            names = [node.arg]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.isidentifier():
            names = [node.value]  # a quoted annotation such as "AppConfig"
        mentions.extend((getattr(node, "lineno", 0), name) for name in names if name in WHOLE_CONFIGURATION_NAMES)
    return sorted(set(mentions))


def test_the_configuration_scan_sees_imports_annotations_and_attributes(tmp_path: Path) -> None:
    module_path = tmp_path / "example.py"
    module_path.write_text(
        "from paperwatch.config import AppConfig\n"
        "def run(app_config: 'AppConfig') -> None:\n"
        "    self.app_config = app_config\n"
        "    build(app_config=None)\n"
        "import paperwatch.config.app_config\n",
        encoding="utf-8",
    )
    lines = {line for line, _ in _whole_configuration_mentions(module_path, "pipeline.example")}
    assert lines == {1, 2, 3, 4, 5}


def test_only_the_composition_root_and_interfaces_handle_the_whole_configuration() -> None:
    violations: list[str] = []
    for module, path in _all_modules().items():
        if module.split(".")[0] in WHOLE_CONFIGURATION_PACKAGES or module in ("", "__main__"):
            continue
        for line, name in _whole_configuration_mentions(path, module):
            violations.append(f"paperwatch.{module} (line {line}) mentions {name}")
    assert not violations, (
        "settings rule, only app, interfaces, deployment and config may handle the whole AppConfig; pass the "
        "settings section, single values, or a small frozen input type built in app instead:\n  "
        + "\n  ".join(violations)
    )
