# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import fnmatch
import json
import logging
import os
import tempfile
from hashlib import sha256
from typing import Dict, Optional, Union
from urllib.parse import urljoin, urlparse

import requests
from filelock import FileLock

from unitorch import get_cache_dir


def is_remote_url(url_or_filename: str) -> bool:
    """Return ``True`` if *url_or_filename* is an HTTP(S) URL."""
    return urlparse(url_or_filename).scheme in ("http", "https")


def url_to_filename(url: str, etag: Optional[str] = None) -> str:
    """Derive a deterministic cache filename from a URL and optional ETag."""
    filename = sha256(url.encode("utf-8")).hexdigest()
    if etag:
        filename += "." + sha256(etag.encode("utf-8")).hexdigest()
    if url.endswith(".h5"):
        filename += ".h5"
    return filename


def _build_auth_headers(
    use_auth_token: Union[bool, str, None] = None,
) -> Dict[str, str]:
    headers = {"user-agent": "unitorch"}
    if isinstance(use_auth_token, str):
        headers["authorization"] = f"Bearer {use_auth_token}"
    elif use_auth_token:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if token is None:
            raise EnvironmentError(
                "use_auth_token=True but no HuggingFace token was found."
            )
        headers["authorization"] = f"Bearer {token}"
    return headers


def get_from_cache(
    url: str,
    cache_dir: Optional[str] = None,
    force_download: bool = False,
    proxies: Optional[Dict] = None,
    etag_timeout: int = 10,
    resume_download: bool = False,
    use_auth_token: Union[bool, str, None] = None,
) -> Optional[str]:
    """Download *url* to *cache_dir* (or the default cache) and return the local path."""
    if cache_dir is None:
        cache_dir = get_cache_dir()
    cache_dir = str(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    headers = _build_auth_headers(use_auth_token)
    url_to_download = url
    etag = None

    try:
        response = requests.head(
            url,
            headers=headers,
            allow_redirects=False,
            proxies=proxies,
            timeout=etag_timeout,
        )
        response.raise_for_status()
        etag = response.headers.get("X-Linked-Etag") or response.headers.get("ETag")
        if etag is None:
            raise OSError(
                "Remote resource has no ETag; reproducibility cannot be guaranteed."
            )
        if 300 <= response.status_code <= 399:
            url_to_download = urljoin(response.url, response.headers["Location"])
    except (requests.exceptions.SSLError, requests.exceptions.ProxyError):
        raise
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        pass  # etag remains None; fall through to cached-file lookup

    filename = url_to_filename(url, etag)
    cache_path = os.path.join(cache_dir, filename)

    if etag is None:
        if os.path.exists(cache_path):
            return cache_path
        stem = filename.split(".")[0]
        candidates = [
            f
            for f in fnmatch.filter(os.listdir(cache_dir), stem + ".*")
            if not f.endswith((".json", ".lock"))
        ]
        if candidates:
            return os.path.join(cache_dir, candidates[-1])
        raise ValueError(
            "No internet connection and the requested files were not found in cache."
        )

    if os.path.exists(cache_path) and not force_download:
        return cache_path

    lock_path = cache_path + ".lock"
    with FileLock(lock_path):
        if os.path.exists(cache_path) and not force_download:
            return cache_path

        if resume_download:
            incomplete_path = cache_path + ".incomplete"
            resume_size = (
                os.stat(incomplete_path).st_size
                if os.path.exists(incomplete_path)
                else 0
            )
            dest = open(incomplete_path, "ab")
        else:
            tmp_fd, incomplete_path = tempfile.mkstemp(dir=cache_dir)
            dest = os.fdopen(tmp_fd, "wb")
            resume_size = 0

        try:
            dl_headers = dict(headers)
            if resume_size:
                dl_headers["Range"] = f"bytes={resume_size}-"
            logging.debug("Downloading %s to %s", url, incomplete_path)
            with requests.get(
                url_to_download, headers=dl_headers, proxies=proxies, stream=True
            ) as r:
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        dest.write(chunk)
        finally:
            dest.close()

        logging.debug("Storing %s in cache at %s", url, cache_path)
        os.replace(incomplete_path, cache_path)

        umask = os.umask(0o666)
        os.umask(umask)
        os.chmod(cache_path, 0o666 & ~umask)

        meta_path = cache_path + ".json"
        with open(meta_path, "w") as meta_file:
            json.dump({"url": url, "etag": etag}, meta_file)

    return cache_path


def cached_path(
    url_or_filename: str,
    cache_dir: Optional[str] = None,
    force_download: bool = False,
    proxies: Optional[Dict] = None,
    resume_download: bool = False,
    use_auth_token: Union[bool, str, None] = None,
) -> Optional[str]:
    """Resolve a URL or local path to a cached local file.

    Downloads remote files on first access and returns the local cache path.

    Args:
        url_or_filename: URL or local filesystem path.
        cache_dir: Override the default cache directory.
        force_download: Re-download even if already cached.
        proxies: Proxy settings forwarded to ``requests``.
        resume_download: Continue an interrupted download.
        use_auth_token: HuggingFace auth token (``True`` reads from the environment).

    Returns:
        Absolute path to the cached file.

    Raises:
        EnvironmentError: File not found locally or remotely.
        ValueError: Unrecognised URL / path format.
    """
    if cache_dir is None:
        cache_dir = get_cache_dir()
    url_or_filename = str(url_or_filename)
    cache_dir = str(cache_dir)

    if is_remote_url(url_or_filename):
        return get_from_cache(
            url_or_filename,
            cache_dir=cache_dir,
            force_download=force_download,
            proxies=proxies,
            resume_download=resume_download,
            use_auth_token=use_auth_token,
        )
    if os.path.exists(url_or_filename):
        return url_or_filename
    if urlparse(url_or_filename).scheme == "":
        raise EnvironmentError(f"File not found: {url_or_filename}")
    raise ValueError(f"Unable to parse as a URL or local path: {url_or_filename}")
