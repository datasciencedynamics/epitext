from importlib.metadata import version

import textprev


def test_version_matches_installed_package():
    assert textprev.__version__ == version("textprev")
