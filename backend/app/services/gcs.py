from google.cloud import storage
from google.auth import default
from datetime import datetime, timedelta
from typing import Optional
import os
from app.core.config import settings


class GCSService:
    def __init__(self):
        self.client = storage.Client(project=settings.google_cloud_project)
        self.bucket_name = settings.gcs_bucket_name
        self.bucket = self.client.bucket(self.bucket_name)

    def upload_file(self, file_path: str, destination_blob_name: str) -> str:
        """Upload a file to Google Cloud Storage."""
        blob = self.bucket.blob(destination_blob_name)
        blob.upload_from_filename(file_path)
        return f"gs://{self.bucket_name}/{destination_blob_name}"

    def upload_file_object(self, file_obj, destination_blob_name: str) -> str:
        """Upload a file object to Google Cloud Storage."""
        blob = self.bucket.blob(destination_blob_name)
        blob.upload_from_file(file_obj)
        return f"gs://{self.bucket_name}/{destination_blob_name}"

    def download_file(self, source_blob_name: str, destination_file_path: str):
        """Download a file from Google Cloud Storage."""
        blob = self.bucket.blob(source_blob_name)
        blob.download_to_filename(destination_file_path)

    def generate_signed_url(self, blob_name: str, expiration_hours: int = 24) -> str:
        """Generate a signed URL for accessing a file in GCS."""
        blob = self.bucket.blob(blob_name)
        
        # Generate signed URL that expires in specified hours
        expiration = datetime.utcnow() + timedelta(hours=expiration_hours)
        
        signed_url = blob.generate_signed_url(
            expiration=expiration,
            method="GET"
        )
        
        return signed_url

    def delete_file(self, blob_name: str):
        """Delete a file from Google Cloud Storage."""
        blob = self.bucket.blob(blob_name)
        blob.delete()

    def list_files(self, prefix: str = ""):
        """List files in the bucket with optional prefix."""
        blobs = self.client.list_blobs(self.bucket_name, prefix=prefix)
        return [blob.name for blob in blobs]

    def file_exists(self, blob_name: str) -> bool:
        """Check if a file exists in GCS."""
        blob = self.bucket.blob(blob_name)
        return blob.exists()

    def get_file_metadata(self, blob_name: str) -> dict:
        """Get metadata for a file in GCS."""
        blob = self.bucket.blob(blob_name)
        blob.reload()
        
        return {
            "name": blob.name,
            "size": blob.size,
            "content_type": blob.content_type,
            "created": blob.time_created,
            "updated": blob.updated,
            "md5_hash": blob.md5_hash,
            "etag": blob.etag
        }


# Create a global instance
gcs_service = GCSService()