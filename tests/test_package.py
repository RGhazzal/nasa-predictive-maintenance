from pathlib import Path

import nasa_pm


def test_package_import():
    package_path = Path(nasa_pm.__file__)

    assert package_path.exists()
    assert package_path.name == "__init__.py"
