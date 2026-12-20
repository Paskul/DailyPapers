"""Exit 0 when uv.lock pins an optional dependency group of paperwatch, 1 when it does not, 2 on wrong use.

Usage: python3 deploy/lock_file_has_extra.py <uv.lock> <extra>

Read only: nothing is resolved or downloaded. The project's entry must list the group under optional-dependencies
and every package it names must have its own entry. deploy/install_application.sh runs it before it changes
anything; src/paperwatch/deployment/hardened_settings.py (lock_file_includes_extra) applies the same rule when
./setup.sh validates the settings, and a test keeps the two in step.
"""

import sys
import tomllib


def lock_file_includes_extra(lock_text: str, extra: str) -> bool:
    lock = tomllib.loads(lock_text)
    packages = [package for package in lock.get("package", []) if isinstance(package, dict)]
    project = next((package for package in packages if package.get("name") == "paperwatch"), {})
    extra_dependencies = project.get("optional-dependencies", {}).get(extra, [])
    names = {dependency.get("name") for dependency in extra_dependencies if isinstance(dependency, dict)}
    return bool(names) and names <= {package.get("name") for package in packages}


def main(arguments: list[str]) -> int:
    if len(arguments) != 2:
        print("usage: lock_file_has_extra.py <uv.lock> <extra>", file=sys.stderr)
        return 2
    lock_path, extra = arguments
    try:
        with open(lock_path, encoding="utf-8") as lock_file:
            lock_text = lock_file.read()
        return 0 if lock_file_includes_extra(lock_text, extra) else 1
    except (OSError, tomllib.TOMLDecodeError) as error:
        print(f"{lock_path} cannot be read as a lock file: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
