"""Upgrade the pinned 11.2 model fetcher without changing its manifests or installer."""
from hashlib import sha256
from pathlib import Path


TRANSFER = '''
def _transfer(target, spec, size, offset, context, report):
    headers = {"User-Agent": "Threadmark/11.3", "Accept-Encoding": "identity"}
    if offset:
        # Always use the original pinned URL. Signed redirect destinations can expire.
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(spec["url"], headers=headers)
    with urllib.request.urlopen(request, timeout=35, context=context) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("Unexpected model redirect.")
        span = response.headers.get("Content-Range")
        if response.status == 206 and offset:
            if span != f"bytes {offset}-{size-1}/{size}":
                raise ValueError("Unexpected model range.")
        elif response.status == 200 and span is None:
            # A server ignoring Range is sending a complete replacement.
            if offset:
                report(0)
            offset = 0
        else:
            raise ValueError("Unexpected model response.")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != size-offset:
            raise ValueError("Unexpected model length.")

        received = checkpoint = offset
        started = time.monotonic()
        with target.open("ab" if offset else "wb", buffering=CHUNK) as stream:
            # read() can wait for a whole MiB forever when a few bytes keep
            # arriving before each socket timeout. read1() returns available data.
            while block := response.read1(128 * 1024):
                received += len(block)
                if received > size:
                    raise ValueError("Oversized model response.")
                stream.write(block)
                report(received)
                now = time.monotonic()
                if now-started >= 45 and received < size:
                    if received-checkpoint < 4096 * (now-started):
                        raise TimeoutError("Model transfer stalled.")
                    checkpoint, started = received, now
        if received != size:
            raise ConnectionError("Incomplete model response.")


def fetch(target, spec, report):
    url = urllib.parse.urlsplit(spec["url"])
    if url.scheme != "https" or not url.hostname:
        raise ValueError("Invalid model source.")
    size = spec.get("archive_size", spec["size"])
    checksum = spec.get("archive_sha256", spec["sha256"])
    context = ssl.create_default_context()
    offset = 0
    for attempt in range(4):
        try:
            _transfer(target, spec, size, offset, context, report)
            if not valid(target, size, checksum):
                raise ValueError("Model integrity check failed.")
            return
        except (OSError, http.client.HTTPException, ValueError) as error:
            # Only the current install's private temporary file may be resumed.
            # Discard a suspect prefix after a malformed range or failed checksum.
            restart = isinstance(error, (ValueError, urllib.error.HTTPError))
            if isinstance(error, urllib.error.HTTPError):
                error.close()
            if attempt == 3:
                raise RuntimeError(
                    f"Could not download a verified model from {url.hostname}. "
                    "Check your connection and available storage, then retry."
                ) from None
            offset = target.stat().st_size if not restart and target.is_file() else 0
            if not 0 < offset < size:
                offset = 0
                target.unlink(missing_ok=True)
                report(0)
            time.sleep(2 ** attempt)


'''


def apply(root):
    path = Path(root) / "engine/model_cache.py"
    data = path.read_bytes()
    if sha256(data).hexdigest() != "8ee93c0ee6281df742a12d44b8be1ca5d702d00a08def6ef81e66fdfbe13cdd7":
        raise ValueError("Expected the original Threadmark 11.2 model cache")
    text = data.decode("utf-8")
    text = text[:text.index("def fetch(")] + TRANSFER.lstrip() + text[text.index("def install("):]
    text = text.replace("import urllib.parse", "import urllib.error\nimport urllib.parse")
    compile(text, str(path), "exec")
    path.write_bytes(text.encode("utf-8"))


if __name__ == "__main__":
    apply(Path.cwd())
