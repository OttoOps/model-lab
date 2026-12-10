import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "model_lab"
CHECKOUT_ONLY = {"weights_lab"}
REPO_ROOT_LOOKUP = re.compile(r"Path\(__file__\)(?:\.resolve\(\))?\.parents\[\d+\]")


def test_package_ships_type_information() -> None:
    assert (PACKAGE / "py.typed").is_file()


def test_installed_modules_resolve_data_paths_from_the_working_directory() -> None:
    offenders = [
        path.relative_to(PACKAGE).as_posix()
        for path in sorted(PACKAGE.rglob("*.py"))
        if path.relative_to(PACKAGE).parts[0] not in CHECKOUT_ONLY
        and REPO_ROOT_LOOKUP.search(path.read_text())
    ]
    assert offenders == []
