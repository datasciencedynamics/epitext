from importlib.metadata import version

import epitext


def test_version_matches_installed_package():
    assert epitext.__version__ == version("epitext")
