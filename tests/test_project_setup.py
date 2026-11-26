from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_source_package_exists() -> None:
    package_init = PROJECT_ROOT / "src" / "dl_final_project" / "__init__.py"
    assert package_init.is_file()
