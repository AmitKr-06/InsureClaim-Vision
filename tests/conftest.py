import os

import pytest


# Every test run uses its own in-memory database and upload folder, never the development files.
@pytest.fixture(scope="session", autouse=True)
def _test_storage(tmp_path_factory):
    os.environ["DATABASE_URL"] = "sqlite://"
    os.environ["UPLOAD_DIR"] = str(tmp_path_factory.mktemp("uploads"))
    yield