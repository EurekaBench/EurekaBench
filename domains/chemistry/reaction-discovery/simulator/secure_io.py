"""Confine host-side I/O to pinned directories; never follow submission links."""
import json
import os
from pathlib import Path
import stat
import tempfile

MAX_FILE = 32 * 1024**2
MAX_TREE = 1024**3


def relative_path(value):
    if not isinstance(value, str) or not value or '\x00' in value:
        raise ValueError('expected a workspace file path')
    if value.startswith('/workspace/'):
        value = value[len('/workspace/'):]
    if value.startswith('/') or any(p in ('', '.', '..') for p in value.split('/')):
        raise ValueError('path must stay inside this workspace')
    return value.split('/')


def open_directory(path):
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def read_at(root_fd, parts, limit=MAX_FILE):
    fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd); fd = following
        file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        try:
            before = os.fstat(file_fd)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > limit:
                raise ValueError('input must be a bounded regular single-link file')
            with os.fdopen(file_fd, 'rb', closefd=False) as stream:
                data = stream.read(limit + 1)
            after = os.fstat(file_fd)
            if len(data) > limit or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('input changed while reading')
            return data
        finally:
            os.close(file_fd)
    finally:
        os.close(fd)


def snapshot_tree(source, destination):
    root_fd = os.dup(source) if isinstance(source, int) else open_directory(source)
    total = 0
    try:
        def visit(fd, relative):
            nonlocal total
            for name in sorted(os.listdir(fd)):
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                parts = [*relative, name]
                if stat.S_ISDIR(info.st_mode):
                    child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                    try: visit(child, parts)
                    finally: os.close(child)
                else:
                    data = read_at(root_fd, parts, MAX_TREE)
                    total += len(data)
                    if total > MAX_TREE: raise ValueError('submission exceeds1GiB')
                    path = Path(destination).joinpath(*parts)
                    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
        visit(root_fd, [])
    finally:
        os.close(root_fd)


def publish_tree(source, destination_fd):
    """Source is a new service-private directory. Destination is inode-pinned."""
    root_fd = open_directory(source)
    total = 0
    try:
        def visit(source_fd, target_fd):
            nonlocal total
            for name in sorted(os.listdir(source_fd)):
                info = os.stat(name, dir_fd=source_fd, follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    try: os.mkdir(name, mode=0o755, dir_fd=target_fd)
                    except FileExistsError: pass
                    child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=source_fd)
                    target = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=target_fd)
                    try: visit(child, target)
                    finally: os.close(child); os.close(target)
                else:
                    data = read_at(source_fd, [name], MAX_TREE); total += len(data)
                    if total > MAX_TREE: raise ValueError('simulation output exceeds1GiB')
                    output = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=target_fd)
                    with os.fdopen(output, 'wb') as stream: stream.write(data)
        visit(root_fd, destination_fd)
    finally:
        os.close(root_fd)


def read_json(path, limit=MAX_FILE):
    path = Path(path); directory = open_directory(path.parent)
    try: raw = read_at(directory, [path.name], limit)
    finally: os.close(directory)
    def reject(value): raise ValueError('non-finite JSON number: ' + value)
    return json.loads(raw, parse_constant=reject)
