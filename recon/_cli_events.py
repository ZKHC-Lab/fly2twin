# SPDX-License-Identifier: Apache-2.0
"""Safe event-file reuse for `recon run` and `recon video` (SCENE_PACKAGE.md 1.4)."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import stat


def _is_event(line):
    try:
        row = json.loads(line)
    except (ValueError, RecursionError):
        return False
    if not isinstance(row, dict):
        return False
    kind = row.get('event')
    return (
        (kind == 'finished' and isinstance(row.get('ok'), bool))
        or (kind == 'run' and 'run' in row and 'stages' in row)
        or (kind == 'stage' and 'stage' in row and 'state' in row)
        or (kind == 'package' and 'path' in row and 'state' in row)
    )


def _open(path, protected):
    path = Path(path)
    target = path.resolve()
    for reserved in protected:
        if target == Path(reserved).resolve():
            raise ValueError(f'conflicts with {reserved}; choose a separate event file')
    try:
        before = path.lstat()
    except FileNotFoundError:
        return path.open('x', encoding='utf-8')
    # Do not truncate through a hard link, open a device or wait for a FIFO. Bound the read even for a binary
    # file with no newlines. Check and truncate the same open file, never reopen it in write mode.
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError('expected a regular file, not a symbolic link, hard link or special file')
    stream = path.open('r+', encoding='utf-8')
    try:
        current = os.fstat(stream.fileno())
        if current.st_nlink != 1 or not os.path.samestat(before, current):
            raise ValueError('file changed while opening')
        limit = 1024 * 1024
        while line := stream.readline(limit + 1):
            if len(line) > limit or not _is_event(line):
                raise ValueError('not a previous event log; choose a new file')
        stream.seek(0)
        stream.truncate()
        return stream
    except BaseException:
        stream.close()
        raise


class EventLog:
    """One JSON object per line, flushed as it happens."""

    def __init__(self, path, protected=()):
        self.stream = _open(path, protected) if path else None

    def __call__(self, event, **fields):
        if self.stream is None:
            return
        time = datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')
        self.stream.write(json.dumps(dict(event=event, time=time, **fields), ensure_ascii=False) + '\n')
        self.stream.flush()

    def close(self):
        if self.stream is not None:
            self.stream.close()
