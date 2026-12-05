import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pytest

from hgrag.config import Settings
from hgrag.store import TenantRegistry


@pytest.fixture(scope="session")
def settings():
    return Settings(embedder="hash")


@pytest.fixture(scope="session")
def registry(settings, tmp_path_factory):
    return TenantRegistry(settings, root=tmp_path_factory.mktemp("var"))


@pytest.fixture(scope="session")
def kg(registry):
    return registry.get("hospital-a")
