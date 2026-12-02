"""Compare checkout bytes with pinned Git blobs, without resetting files/config.

Some hosted filesystems normalize executable bits or materialize symlinks.
Those representations are acceptable only if effective source bytes agree.
"""
import hashlib
import os
import posixpath
import subprocess
from pathlib import PurePosixPath

from eval_common import sha256


class GitContent:
    def __init__(self, root, overrides):
        self.root = root.resolve()
        self.overrides = overrides
        raw = subprocess.check_output(['git', '-C', str(root), 'ls-tree', '-r', '-z', 'HEAD'])
        self.entries = {}
        for item in raw.split(b'\0'):
            if item:
                header, name = item.split(b'\t', 1)
                mode, kind, oid = header.decode().split()
                self.entries[name.decode()] = (mode, kind, oid)
        self.reader = subprocess.Popen(['git', '-C', str(root), 'cat-file', '--batch'],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.hashes, self.links = {}, {}
        self.verified_materialized_files = set()

    def close(self):
        self.reader.stdin.close()
        self.reader.stdout.close()
        self.reader.wait()

    def blob(self, oid):
        self.reader.stdin.write((oid + '\n').encode())
        self.reader.stdin.flush()
        header = self.reader.stdout.readline().decode().strip().split()
        if len(header) != 3 or header[1] != 'blob':
            raise ValueError('Missing pinned source blob')
        size = int(header[2])
        if size > 4 * 1024 * 1024:
            remaining = size
            while remaining:
                block = self.reader.stdout.read(min(1024 * 1024, remaining))
                if not block:
                    raise ValueError('Truncated oversized source blob')
                remaining -= len(block)
            self.reader.stdout.read(1)
            raise ValueError('Oversized pinned source blob')
        data = self.reader.stdout.read(size)
        if len(data) != size or self.reader.stdout.read(1) != b'\n':
            raise ValueError('Truncated pinned source blob')
        return data

    def link(self, name):
        if name not in self.links:
            self.links[name] = self.blob(self.entries[name][2]).decode()
        return self.links[name]

    def resolve(self, name):
        """Resolve links in Git, including a symlinked directory prefix."""
        seen = set()
        for _ in range(64):
            if name in seen:
                raise ValueError('Cyclic pinned symlink')
            seen.add(name)
            parts = PurePosixPath(name).parts
            replaced = False
            for i in range(1, len(parts) + 1):
                prefix = '/'.join(parts[:i])
                if self.entries.get(prefix, (None,))[0] != '120000':
                    continue
                target = self.link(prefix)
                if target.startswith('/') or '\\' in target:
                    raise ValueError('Pinned symlink target is not a safe relative path')
                name = posixpath.normpath(posixpath.join(posixpath.dirname(prefix), target, *parts[i:]))
                if name == '..' or name.startswith('../'):
                    raise ValueError('Pinned symlink escapes checkout')
                replaced = True
                break
            if not replaced:
                return name
        raise ValueError('Pinned symlink depth exceeded')

    def expected_hash(self, name):
        if name in self.overrides:
            return self.overrides[name]
        oid = self.entries[name][2]
        if oid not in self.hashes:
            self.hashes[oid] = hashlib.sha256(self.blob(oid)).hexdigest()
        return self.hashes[oid]

    def verify_at(self, actual, expected, depth=0):
        if depth > 64:
            raise ValueError('Materialized directory nesting exceeded')
        if not actual.resolve().is_relative_to(self.root):
            raise ValueError('Worktree path escapes checkout')
        resolved = self.resolve(expected)
        entry = self.entries.get(resolved)
        if entry is not None:
            if entry[0] not in ('100644', '100755') or not actual.is_file():
                raise ValueError('Pinned source file type mismatch')
            if sha256(actual) != self.expected_hash(resolved):
                raise ValueError('Effective source bytes differ from pinned Git blob')
            self.verified_materialized_files.add(actual.relative_to(self.root).as_posix())
            return
        # A Git directory has no blob in ls-tree -r. Verify every expected child;
        # never approve arbitrary files merely because they are under this path.
        if not actual.is_dir():
            raise ValueError('Pinned directory target is missing')
        prefix = resolved + '/'
        children = {name[len(prefix):].split('/')[0] for name in self.entries if name.startswith(prefix)}
        if not children:
            raise ValueError('Pinned directory target absent from Git tree')
        extra = {path.name for path in actual.iterdir()} - children - {'__pycache__'}
        if extra:
            raise ValueError('Unexpected files inside materialized directory: ' + ', '.join(sorted(extra)[:8]))
        for child in sorted(children):
            self.verify_at(actual / child, prefix + child, depth + 1)

    def classify(self, relative):
        entry = self.entries.get(relative)
        if entry is None:
            raise ValueError('Changed path is absent from pinned Git tree')
        actual = self.root / relative
        if entry[0] == '120000':
            if actual.is_symlink():
                if os.readlink(actual) != self.link(relative):
                    raise ValueError('Symlink target differs from pinned Git target')
                self.verify_at(actual, relative)
                return 'symlink_content_verified'
            self.verify_at(actual, relative)
            return 'materialized_symlink_content_verified'
        if actual.is_symlink():
            raise ValueError('Regular tracked file replaced by a symlink')
        self.verify_at(actual, relative)
        return 'regular_file_content_verified'
