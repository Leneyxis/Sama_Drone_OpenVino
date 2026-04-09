"""MinIOStorage — upload / download OpenVINO IR blobs.

Wraps the ``boto3`` S3-compatible client so the rest of the codebase
never imports boto3 directly.

Usage example::

    storage = MinIOStorage.from_settings()
    url = await storage.upload("v1/model.xml", open("model.xml", "rb").read())
"""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import structlog

from Sama_core.config import settings

logger = structlog.get_logger()


class MinIOStorage:
    """Upload / download IR files to a MinIO (S3-compatible) bucket.

    Usage example::

        storage = MinIOStorage.from_settings()
        presigned = await storage.upload("v1/yolov8.xml", xml_bytes)
    """

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        *,
        secure: bool = False,
    ) -> None:
        self._endpoint = endpoint
        self._access_key = access_key
        self._secret_key = secret_key
        self._bucket = bucket
        self._secure = secure
        self._client = self._make_client()

    @classmethod
    def from_settings(cls) -> MinIOStorage:
        """Create an instance from the global :data:`~Sama_core.config.settings`.

        Usage example::

            storage = MinIOStorage.from_settings()
        """
        return cls(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            bucket=settings.minio_bucket,
            secure=settings.minio_secure,
        )

    def _make_client(self) -> object:
        import boto3  # noqa: PLC0415
        from botocore.config import Config  # noqa: PLC0415

        scheme = "https" if self._secure else "http"
        return boto3.client(
            "s3",
            endpoint_url=f"{scheme}://{self._endpoint}",
            aws_access_key_id=self._access_key,
            aws_secret_access_key=self._secret_key,
            config=Config(signature_version="s3v4"),
        )

    def _ensure_bucket(self) -> None:
        import botocore.exceptions  # noqa: PLC0415

        client = self._client
        try:
            client.head_bucket(Bucket=self._bucket)  # type: ignore[union-attr]
        except botocore.exceptions.ClientError:
            client.create_bucket(Bucket=self._bucket)  # type: ignore[union-attr]

    async def upload(self, key: str, data: bytes) -> str:
        """Upload *data* to *key* and return its presigned GET URL.

        Usage example::

            url = await storage.upload("v2/model.xml", xml_bytes)
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._upload_sync, key, data)

    def _upload_sync(self, key: str, data: bytes) -> str:
        self._ensure_bucket()
        client = self._client
        client.put_object(  # type: ignore[union-attr]
            Bucket=self._bucket, Key=key, Body=io.BytesIO(data)
        )
        url = client.generate_presigned_url(  # type: ignore[union-attr]
            "get_object",
            Params={"Bucket": self._bucket, "Key": key},
            ExpiresIn=3600 * 24 * 7,  # 7 days
        )
        logger.info("minio_uploaded", key=key)
        return url

    async def download(self, key: str) -> bytes:
        """Download the object at *key* and return its bytes.

        Usage example::

            data = await storage.download("v2/model.xml")
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._download_sync, key)

    def _download_sync(self, key: str) -> bytes:
        client = self._client
        resp = client.get_object(Bucket=self._bucket, Key=key)  # type: ignore[union-attr]
        return resp["Body"].read()

    async def delete(self, key: str) -> None:
        """Delete the object at *key*.

        Usage example::

            await storage.delete("v2/model.xml")
        """
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self._client.delete_object(  # type: ignore[union-attr]
                Bucket=self._bucket, Key=key
            ),
        )
