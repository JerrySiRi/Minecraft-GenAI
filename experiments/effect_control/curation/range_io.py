"""Read verified ranges of one immutable public blob with bounded memory."""
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

from inventory import client


def ranges(url, size, etag, workers=5, chunk_size=2 * 1024 * 1024):
    def fetch(start):
        end = min(size, start + chunk_size) - 1
        headers = {"Range": f"bytes={start}-{end}"}
        if etag:
            headers["If-Match"] = etag
        for attempt in range(4):
            try:
                with client().get(url, headers=headers, timeout=(8, 18)) as response:
                    response.raise_for_status()
                    expected = f"bytes {start}-{end}/{size}"
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range") != expected
                    ):
                        raise IOError(
                            "Incorrect byte range: " + str(response.headers.get("Content-Range"))
                        )
                    if len(response.content) != end - start + 1:
                        raise IOError("Truncated response")
                    return response.content
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(0.5 * (attempt + 1))

    starts = iter(range(0, size, chunk_size))
    from collections import deque

    with ThreadPoolExecutor(workers) as pool:
        pending = deque(pool.submit(fetch, s) for s in islice(starts, workers))
        while pending:
            chunk = pending.popleft().result()
            s = next(starts, None)
            if s is not None:
                pending.append(pool.submit(fetch, s))
            yield chunk
