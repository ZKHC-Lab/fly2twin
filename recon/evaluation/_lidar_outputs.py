# SPDX-License-Identifier: Apache-2.0
"""LiDAR outputs are new files only, including NumPy archives and JSON sidecars."""

import json
from pathlib import Path


def cloud_path(path):
    """Match np.savez's case-sensitive append (not suffix replacement)."""
    if path is None:
        return None
    return Path(path) if str(path).endswith('.npz') else Path(str(path) + '.npz')


def check_outputs(*paths):
    """Reject conflicts before loading inputs. Existing names include every hard link to any input."""
    seen = []
    for path in paths:
        if path is None:
            continue
        # Resolve parent aliases, but keep the final name so even dangling symlinks count.
        target = path.parent.resolve() / path.name
        if target.is_symlink() or target.exists():
            raise ValueError(f'Output already exists; refusing to overwrite: {path}')
        for other in seen:
            if target == other or other in target.parents or target in other.parents:
                raise ValueError(f'Output paths conflict: {other} and {path}')
        seen.append(target)


def new_output(path):
    # Preflight is not a lock: create exclusively and write through this handle, never reopen by name.
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open('xb')


def write_json(path, value):
    data = json.dumps(value, indent=2, allow_nan=False) + '\n'
    with new_output(path) as stream:
        stream.write(data.encode('utf-8'))
