"""Document and index storage backends.

``STORAGE_BACKEND`` selects where uploaded documents and the serialised FAISS
index live:

- ``local`` (default): a folder on disk (``DATA_DIR``, default ``./data``)
- ``azure_blob``: an Azure Blob Storage container, authenticated with
  Microsoft Entra ID (managed identity in Azure, ``az login`` locally), so no
  storage keys or connection strings are needed

Layout, identical in both backends::

    documents/<file name>     raw uploaded files
    index/faiss.index         serialised FAISS index
    index/metadata.json       chunk text + provenance + embedder name
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

DOCS_PREFIX = "documents/"
INDEX_KEY = "index/faiss.index"
META_KEY = "index/metadata.json"


class Storage(Protocol):
    def list_documents(self) -> list[str]: ...
    def read(self, key: str) -> bytes | None: ...
    def write(self, key: str, data: bytes) -> None: ...
    def delete(self, key: str) -> None: ...


class LocalStorage:
    def __init__(self, root: str | Path = "data"):
        self.root = Path(root)
        (self.root / DOCS_PREFIX).mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError(f"Invalid storage key: {key!r}")
        return path

    def list_documents(self) -> list[str]:
        folder = self.root / DOCS_PREFIX
        return sorted(p.name for p in folder.iterdir() if p.is_file())

    def read(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.exists() else None

    def write(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


class AzureBlobStorage:
    def __init__(self, account_url: str, container: str):
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient

        service = BlobServiceClient(account_url=account_url,
                                    credential=DefaultAzureCredential())
        self._container = service.get_container_client(container)

    def list_documents(self) -> list[str]:
        return sorted(
            blob.name[len(DOCS_PREFIX):]
            for blob in self._container.list_blobs(name_starts_with=DOCS_PREFIX)
        )

    def read(self, key: str) -> bytes | None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            return self._container.download_blob(key).readall()
        except ResourceNotFoundError:
            return None

    def write(self, key: str, data: bytes) -> None:
        self._container.upload_blob(key, data, overwrite=True)

    def delete(self, key: str) -> None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            self._container.delete_blob(key)
        except ResourceNotFoundError:
            pass


def get_storage(backend: str | None = None) -> Storage:
    backend = (backend or os.environ.get("STORAGE_BACKEND", "local")).lower()
    if backend == "local":
        return LocalStorage(os.environ.get("DATA_DIR", "data"))
    if backend == "azure_blob":
        return AzureBlobStorage(
            account_url=os.environ["AZURE_STORAGE_ACCOUNT_URL"],
            container=os.environ.get("AZURE_STORAGE_CONTAINER", "docchat"),
        )
    raise ValueError(f"Unknown STORAGE_BACKEND: {backend!r}")
