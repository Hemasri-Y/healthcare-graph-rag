"""Step 6: tenant-partitioned persistence.

LocalBlobStore / LocalCosmosStore run anywhere. AzureBlobStore / AzureCosmosStore are
thin adapters over the Azure SDKs: they are NOT exercised by the test-suite (no Azure
credentials in CI) and are selected only when HGR_STORAGE=azure.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from .config import Settings
from .kg import KnowledgeGraph

# tenant -> corpus directory (hospital_tenant_id is the partition key everywhere)
TENANT_DIRS = {"hospital-a": "data/corpus", "hospital-b": "data/corpus_b"}


def _safe(part: str) -> str:
    if not part or "/" in part or "\\" in part or part.startswith("."):
        raise ValueError(f"illegal path component: {part!r}")
    return part


class LocalBlobStore:
    """Raw documents + graph snapshots: <root>/blob/<tenant>/<name>."""

    def __init__(self, root: str | Path):
        self.root = Path(root) / "blob"

    def put(self, tenant: str, name: str, data: bytes | str):
        p = self.root / _safe(tenant) / _safe(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data.encode() if isinstance(data, str) else data)

    def get(self, tenant: str, name: str) -> bytes:
        return (self.root / _safe(tenant) / _safe(name)).read_bytes()


class LocalCosmosStore:
    """Adjacency lists, partitioned by hospital_tenant_id: point reads by (tenant, entity_id)."""

    def __init__(self, root: str | Path):
        self.root = Path(root) / "cosmos"

    def upsert_adjacency(self, tenant: str, adjacency: dict[str, list[dict]]):
        d = self.root / _safe(tenant)
        d.mkdir(parents=True, exist_ok=True)
        (d / "adjacency.json").write_text(json.dumps(adjacency))

    def read_adjacency(self, tenant: str, entity_id: str) -> list[dict]:
        f = self.root / _safe(tenant) / "adjacency.json"
        return json.loads(f.read_text()).get(entity_id, []) if f.exists() else []


class AzureBlobStore:  # pragma: no cover - requires Azure credentials
    def __init__(self, conn_str: str, container: str = "hgrag"):
        from azure.storage.blob import BlobServiceClient

        self.c = BlobServiceClient.from_connection_string(conn_str).get_container_client(container)

    def put(self, tenant, name, data):
        self.c.upload_blob(f"{_safe(tenant)}/{_safe(name)}", data, overwrite=True)

    def get(self, tenant, name):
        return self.c.download_blob(f"{_safe(tenant)}/{_safe(name)}").readall()


class AzureCosmosStore:  # pragma: no cover - requires Azure credentials
    def __init__(self, endpoint: str, key: str, db: str = "hgrag", container: str = "graph"):
        from azure.cosmos import CosmosClient, PartitionKey

        d = CosmosClient(endpoint, key).create_database_if_not_exists(db)
        self.c = d.create_container_if_not_exists(container, partition_key=PartitionKey(path="/hospital_tenant_id"))

    def upsert_adjacency(self, tenant, adjacency):
        for eid, edges in adjacency.items():
            self.c.upsert_item({"id": eid, "hospital_tenant_id": tenant, "edges": edges})

    def read_adjacency(self, tenant, entity_id):
        try:
            return self.c.read_item(entity_id, partition_key=tenant)["edges"]
        except Exception:
            return []


class TenantRegistry:
    """Builds and persists one isolated KnowledgeGraph per tenant."""

    def __init__(self, settings: Settings, root: str | Path | None = None, ontology: str = "data/ontology.json",
                 tenant_dirs: dict[str, str] | None = None):
        self.settings = settings
        self.root = Path(root or settings.state_dir)
        self.ontology = ontology
        self.dirs = tenant_dirs or TENANT_DIRS
        if os.getenv("HGR_STORAGE") == "azure":  # pragma: no cover - needs Azure credentials; untested
            self.blob = AzureBlobStore(os.environ["AZURE_STORAGE_CONNECTION_STRING"])
            self.cosmos = AzureCosmosStore(os.environ["COSMOS_ENDPOINT"], os.environ["COSMOS_KEY"])
        else:
            self.blob, self.cosmos = LocalBlobStore(self.root), LocalCosmosStore(self.root)
        self._kgs: dict[str, KnowledgeGraph] = {}
        self._lock = threading.Lock()
        self.embedder = None   # optional serving embedder injected into every graph

    def _attach(self, kg: KnowledgeGraph):
        # only reuse a serving embedder that is the SAME model the index was built with; vectors from
        # different models (or dimensions) are not comparable and would silently break retrieval
        if self.embedder is not None and self.embedder.name == kg.build_emb_name:
            kg._emb = self.embedder

    def attach_embedder(self, emb):
        self.embedder = emb
        for kg in self._kgs.values():
            self._attach(kg)

    def tenants(self) -> list[str]:
        return sorted(self.dirs)

    def get(self, tenant: str) -> KnowledgeGraph:
        if tenant not in self.dirs:
            raise KeyError(f"unknown tenant {tenant!r}")
        with self._lock:   # build each tenant graph exactly once, even under concurrent first requests
            if tenant not in self._kgs:
                kg = KnowledgeGraph.from_dir(self.dirs[tenant], self.ontology, self.settings, tenant)
                self.blob.put(tenant, "graph_snapshot.json", json.dumps(kg.snapshot()))
                self.cosmos.upsert_adjacency(tenant, kg.adjacency())
                self._kgs[tenant] = kg
            kg = self._kgs[tenant]
            self._attach(kg)
            return kg
