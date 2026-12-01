"""Fixtures: the three backends the store is tested on. ``moto`` stands in for S3, in process and as a local server."""

from __future__ import annotations

import socket
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import boto3
import pytest
from moto import mock_aws
from moto.server import ThreadedMotoServer

from agentic_eval_pylib.store import Backend, LocalBackend, S3Backend

REGION: str = "us-east-1"


@pytest.fixture(autouse=True)
def _fake_aws_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let a test reach a real AWS account, whatever the developer's shell has set."""

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    monkeypatch.delenv("AWS_PROFILE", raising=False)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


@pytest.fixture(scope="session")
def moto_server_url() -> Iterator[str]:
    server: ThreadedMotoServer = ThreadedMotoServer(ip_address="127.0.0.1", port=_free_port(), verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    yield f"http://{host}:{port}"
    server.stop()


S3Factory = Callable[..., S3Backend]


@pytest.fixture(params=["s3-moto", "s3-moto-server"])
def s3_factory(request: pytest.FixtureRequest, moto_server_url: str) -> Iterator[S3Factory]:
    """Makes an S3 backend on a fresh bucket. Keyword arguments go to ``S3Backend`` (``sse``, ``retention_tag``)."""

    bucket: str = f"evalstore-{uuid.uuid4().hex[:12]}"

    def make(**kwargs: Any) -> S3Backend:
        if request.param == "s3-moto":
            client: Any = boto3.client("s3", region_name=REGION)
            client.create_bucket(Bucket=bucket)
            return S3Backend(bucket, client=client, **kwargs)
        client = boto3.client("s3", region_name=REGION, endpoint_url=moto_server_url)
        client.create_bucket(Bucket=bucket)
        return S3Backend(bucket, endpoint_url=moto_server_url, region=REGION, **kwargs)

    if request.param == "s3-moto":
        with mock_aws():
            yield make
    else:
        yield make


@pytest.fixture(params=["local", "s3-moto", "s3-moto-server"])
def backend(request: pytest.FixtureRequest, tmp_path: Path, moto_server_url: str) -> Iterator[Backend]:
    """The same store tests run on every backend."""

    if request.param == "local":
        yield LocalBackend(tmp_path / "store")
        return
    bucket: str = f"evalstore-{uuid.uuid4().hex[:12]}"
    if request.param == "s3-moto":
        with mock_aws():
            client: Any = boto3.client("s3", region_name=REGION)
            client.create_bucket(Bucket=bucket)
            yield S3Backend(bucket, client=client)
    else:
        client = boto3.client("s3", region_name=REGION, endpoint_url=moto_server_url)
        client.create_bucket(Bucket=bucket)
        yield S3Backend(bucket, endpoint_url=moto_server_url, region=REGION)
