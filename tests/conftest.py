import pytest

from weedsite.sites import read


@pytest.fixture(scope="session")
def rows():
    return read()
