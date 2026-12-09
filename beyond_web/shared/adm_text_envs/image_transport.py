"""Bounded retries for the exact native image URL; never substitute images."""
import hashlib
from io import BytesIO
import os
from pathlib import Path
import time

from PIL import Image, UnidentifiedImageError
import requests

from .core import append_jsonl


def download_native_image(url):
    for attempt in range(1, 5):
        status = None
        try:
            with requests.get(url, timeout=(10, 45)) as response:
                status = response.status_code
                response.raise_for_status()
                with Image.open(BytesIO(response.content)) as source:
                    return source.convert('RGB')
        except (requests.RequestException, UnidentifiedImageError, OSError) as exc:
            transient = (isinstance(exc, (requests.ConnectionError, requests.Timeout))
                         or status in (408, 429, 500, 502, 503, 504)
                         or (status == 200 and isinstance(exc, OSError)))
            retry = transient and attempt < 4
            root = os.environ.get('ADM_STORAGE')
            if root:
                append_jsonl(Path(root) / 'image_transport_events.jsonl', {
                    'at': time.time(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                    'url_sha256': hashlib.sha256(url.encode()).hexdigest(),
                    'attempt': attempt, 'http_status': status,
                    'error_type': type(exc).__name__, 'will_retry': retry,
                })
            if not retry:
                raise
            time.sleep(2 ** attempt)
