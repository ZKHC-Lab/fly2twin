# SPDX-License-Identifier: Apache-2.0
"""Read and check a Fly2Twin scene package (.f2t). Standard library only; Python 3.8 or later.

This file does not import anything else from the repository, so another project can copy it as it is (for
example as ``fly2twin_scenepkg.py``) instead of installing Fly2Twin. The format is specified in
recon/docs/SCENE_PACKAGE.md of the Fly2Twin repository.

    python3 reader.py info PACKAGE           manifest summary; checks the structure, hashes nothing
    python3 reader.py verify PACKAGE         every check, including the SHA-256 of every member
    python3 reader.py extract PACKAGE DIR    verified extraction into a new or empty directory

Each command prints one JSON object. Exit status: 0 valid, 1 not a valid package (the JSON names the error
code), 2 command-line usage.

In Python:

    with open_package('scene.f2t') as package:
        notes = package.verify()               # raises PackageError(code, message)
        args = package.import_args()           # {'title': ..., 'up': 'z', 'scale': 1.0}
        with package.open('gaussians.ply') as stream:
            ...                                # package.size('gaussians.ply') bytes

A package is a ZIP archive (or a directory with the same files); ``open_package`` accepts both.
"""

import hashlib
import json
import math
import os
import re
import stat
import sys
import zipfile

FORMAT = 'fly2twin.scene-package'
VERSION = (1, 0)  # the format version this reader implements
MANIFEST = 'manifest.json'
GAUSSIANS = 'gaussians.ply'
CAMERAS = 'cameras.json'
CLOUD = 'cloud.ply'
THUMBNAIL = 'thumbnail.jpg'
SECTIONS = {GAUSSIANS: 'gaussians', CAMERAS: 'cameras', CLOUD: 'cloud', THUMBNAIL: 'thumbnail'}
REQUIRED = (GAUSSIANS, CAMERAS)
MAX_MANIFEST_BYTES = 1 << 20
MAX_CAMERAS_BYTES = 256 << 20
MAX_NAME_CHARS = 80
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z')
SHA256 = re.compile(r'[0-9a-f]{64}\Z')
VERSION_TEXT = re.compile(r'(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z')
CHUNK = 1 << 20
GAUSSIAN_FIELDS = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2']
GAUSSIAN_FIELDS += ['rot_0', 'rot_1', 'rot_2', 'rot_3']
PLY_SIZES = {
    'char': 1, 'uchar': 1, 'int8': 1, 'uint8': 1, 'short': 2, 'ushort': 2, 'int16': 2, 'uint16': 2,
    'int': 4, 'uint': 4, 'int32': 4, 'uint32': 4, 'float': 4, 'float32': 4, 'double': 8, 'float64': 8,
}  # fmt: skip
FLOAT32 = ('float', 'float32')
UINT8 = ('uchar', 'uint8')

__all__ = ['FORMAT', 'VERSION', 'PackageError', 'ScenePackage', 'open_package', 'ply_header', 'main']


class PackageError(Exception):
    """A package that cannot be used. `code` is one of the codes listed in SCENE_PACKAGE.md."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self):
        return '%s: %s' % (self.code, self.message)


def _fail(code, message):
    raise PackageError(code, message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, size):
    return isinstance(value, list) and len(value) == size and all(_number(x) for x in value)


def _matrix(value, rows, cols):
    return isinstance(value, list) and len(value) == rows and all(_vector(row, cols) for row in value)


def _integer(value, low=None):
    return type(value) is int and (low is None or value >= low)


def ply_header(stream, size):
    """Parse the header of a binary little-endian PLY with one element. Returns (count, [(name, type)], bytes of
    the header). Raises ValueError for anything else, including a body whose length is not count x stride."""
    if stream.readline(16).rstrip(b'\r\n') != b'ply':
        raise ValueError('not a PLY file')
    used = None
    fmt, element, count, properties = None, None, None, []
    for _ in range(4096):
        line = stream.readline(1024)
        if not line.endswith(b'\n'):
            raise ValueError('truncated or overlong PLY header line')
        words = line.decode('ascii').split()
        if not words or words[0] in ('comment', 'obj_info'):
            continue
        if words[0] == 'format':
            fmt = words[1:]
        elif words[0] == 'element':
            if element is not None or len(words) != 3:
                raise ValueError('a package PLY has exactly one element')
            element, count = words[1], int(words[2])
        elif words[0] == 'property':
            if element is None or len(words) != 3 or words[1] not in PLY_SIZES:
                raise ValueError('only scalar properties of the one element are allowed: %s' % line.strip())
            properties.append((words[2], words[1]))
        elif words[0] == 'end_header':
            used = stream.tell() if hasattr(stream, 'tell') else None
            break
        else:
            raise ValueError('unexpected PLY header line: %s' % line.strip())
    else:
        raise ValueError('PLY header too long')
    if fmt != ['binary_little_endian', '1.0'] or element != 'vertex' or count is None or count < 0 or not properties:
        raise ValueError('expected format binary_little_endian 1.0 and one vertex element')
    names = [name for name, _ in properties]
    if len(set(names)) != len(names):
        raise ValueError('duplicate PLY property names')
    stride = sum(PLY_SIZES[kind] for _, kind in properties)
    if used is None:
        raise ValueError('cannot measure the PLY header')
    if size - used != count * stride:
        raise ValueError('PLY body is %d bytes, expected %d vertices x %d bytes' % (size - used, count, stride))
    return count, properties, used


def gaussian_sh_degree(properties):
    """SH degree of a Gaussian PLY whose properties are all float32 and include the required fields."""
    kinds = dict(properties)
    missing = [name for name in GAUSSIAN_FIELDS if name not in kinds]
    if missing:
        raise ValueError('missing Gaussian properties: %s' % ', '.join(missing))
    if any(kind not in FLOAT32 for _, kind in properties):
        raise ValueError('every Gaussian property must be float32')
    rest = sorted(int(name[7:]) for name in kinds if re.match(r'f_rest_(0|[1-9][0-9]*)\Z', name))
    degree = {0: 0, 9: 1, 24: 2, 45: 3}.get(len(rest))
    if degree is None or rest != list(range(len(rest))):
        raise ValueError('f_rest_* must be 0, 9, 24 or 45 consecutive fields (SH degree 0-3)')
    return degree


class ScenePackage:
    """An opened package: a ZIP archive or a directory holding manifest.json and the member files."""

    def __init__(self, path):
        self.path = os.fspath(path)
        self._zip = None
        self._notes = []
        if not os.path.exists(self.path):
            _fail('not_found', 'no such file or directory: %s' % self.path)
        if os.path.isdir(self.path):
            self._sizes = {}
            for name in sorted(os.listdir(self.path)):
                full = os.path.join(self.path, name)
                mode = os.lstat(full).st_mode
                if stat.S_ISREG(mode) and NAME.match(name):
                    self._sizes[name] = os.path.getsize(full)
                else:
                    self._notes.append('ignored directory entry %r' % name)
        else:
            try:
                self._zip = zipfile.ZipFile(self.path)
            except (zipfile.BadZipFile, OSError) as error:
                _fail('not_a_package', 'not a ZIP archive: %s (%s)' % (self.path, error))
            self._sizes = {}
            for info in self._zip.infolist():
                name = info.filename
                if not NAME.match(name):
                    self.close()
                    _fail('bad_container', 'member name not allowed (flat ASCII names only): %r' % name)
                if name in self._sizes:
                    self.close()
                    _fail('bad_container', 'duplicate member %s' % name)
                if info.flag_bits & 0x1:
                    self.close()
                    _fail('bad_container', 'encrypted member %s' % name)
                if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    self.close()
                    _fail('bad_container', 'member %s uses compression method %d' % (name, info.compress_type))
                self._sizes[name] = info.file_size
        if MANIFEST not in self._sizes:
            self.close()
            _fail('not_a_package', 'no %s in %s' % (MANIFEST, self.path))
        try:
            self.manifest = self._check_manifest()
        except PackageError:
            self.close()
            raise

    # ----------------------------------------------------------------- access
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._zip is not None:
            self._zip.close()
            self._zip = None

    def names(self):
        """Every member present, manifest included."""
        return sorted(self._sizes)

    def size(self, name):
        if name not in self._sizes:
            _fail('missing_member', 'no member %s' % name)
        return self._sizes[name]

    def open(self, name):
        """Binary stream of one member. For a ZIP member, reading it to the end also checks its CRC-32."""
        self.size(name)
        if self._zip is not None:
            return self._zip.open(name)
        return open(os.path.join(self.path, name), 'rb')

    def read_json(self, name, limit):
        if self.size(name) > limit:
            _fail('bad_manifest' if name == MANIFEST else 'bad_cameras', '%s exceeds %d bytes' % (name, limit))
        try:
            with self.open(name) as stream:
                return json.loads(stream.read().decode('utf-8'))
        except (UnicodeDecodeError, ValueError) as error:
            _fail('bad_manifest' if name == MANIFEST else 'bad_cameras', '%s is not UTF-8 JSON: %s' % (name, error))
        except zipfile.BadZipFile as error:
            _fail('bad_container', 'cannot read %s: %s' % (name, error))

    def scene_id(self):
        """'GS_' + the first 24 hex digits of the SHA-256 of gaussians.ply (SCENE_PACKAGE.md 2.7): the same model
        imported from a package or as a bare PLY gets the same id."""
        return 'GS_' + self.manifest['files'][GAUSSIANS]['sha256'][:24]

    def import_args(self):
        """Arguments for an importer that takes a title, an up axis and metres per unit: the package frame is metres
        with +Z up, so no axis detection or unit guess is needed."""
        return dict(title=self.manifest['scene']['name'], up='z', scale=1.0)

    # ----------------------------------------------------------------- checks
    def _check_manifest(self):
        m = self.read_json(MANIFEST, MAX_MANIFEST_BYTES)

        def need(condition, message):
            if not condition:
                _fail('bad_manifest', message)

        need(isinstance(m, dict), 'manifest is not a JSON object')
        need(m.get('format') == FORMAT, 'format is %r, expected %r' % (m.get('format'), FORMAT))
        version = m.get('format_version')
        match = VERSION_TEXT.match(version) if isinstance(version, str) else None
        need(match is not None, 'format_version must be a "MAJOR.MINOR" string')
        major, minor = int(match.group(1)), int(match.group(2))
        if major != VERSION[0]:
            _fail('unsupported_version', 'format_version %s; this reader implements %d.x' % (version, VERSION[0]))
        if minor > VERSION[1]:
            self._notes.append('format_version %s is newer than this reader (%d.%d): unknown fields are ignored'
                               % (version, VERSION[0], VERSION[1]))  # fmt: skip
        need(isinstance(m.get('created_utc'), str), 'created_utc must be a string')
        producer = m.get('producer')
        need(isinstance(producer, dict) and isinstance(producer.get('name'), str), 'producer.name must be a string')
        scene = m.get('scene')
        need(isinstance(scene, dict), 'scene must be an object')
        name = scene.get('name')
        need(isinstance(name, str) and 0 < len(name) <= MAX_NAME_CHARS and name == name.strip() and name.isprintable(),
             'scene.name must be 1-%d printable characters without surrounding spaces' % MAX_NAME_CHARS)  # fmt: skip
        frame = m.get('frame')
        need(isinstance(frame, dict), 'frame must be an object')
        need(frame.get('units') == 'meters', 'frame.units must be "meters"')
        need(frame.get('up_axis') == '+Z', 'frame.up_axis must be "+Z"')
        need(frame.get('handedness') == 'right', 'frame.handedness must be "right"')
        transform = frame.get('package_from_export')
        need(_matrix(transform, 4, 4) and transform[3] == [0, 0, 0, 1], 'frame.package_from_export must be a 4x4 matrix with last row 0 0 0 1')  # fmt: skip
        for key, flag in (('scale', 'measured'), ('up', 'reliable')):
            block = m.get(key)
            need(isinstance(block, dict) and type(block.get(flag)) is bool and isinstance(block.get('source'), str),
                 '%s must be an object with boolean %s and string source' % (key, flag))  # fmt: skip
        warnings = m.get('warnings')
        need(isinstance(warnings, list) and all(isinstance(w, dict) and isinstance(w.get('code'), str)
             and isinstance(w.get('message'), str) for w in warnings), 'warnings must be a list of {code, message}')  # fmt: skip
        bounds = m.get('bounds')
        need(isinstance(bounds, dict) and _vector(bounds.get('min'), 3) and _vector(bounds.get('max'), 3)
             and all(a <= b for a, b in zip(bounds['min'], bounds['max'])), 'bounds must have min <= max (3 numbers each)')  # fmt: skip
        gaussians = m.get('gaussians')
        need(isinstance(gaussians, dict) and _integer(gaussians.get('count'), 1)
             and gaussians.get('sh_degree') in (0, 1, 2, 3), 'gaussians must give count >= 1 and sh_degree 0-3')  # fmt: skip
        cameras = m.get('cameras')
        need(isinstance(cameras, dict) and _integer(cameras.get('count'), 1), 'cameras must give count >= 1')
        cloud = m.get('cloud')
        need(
            cloud is None or (isinstance(cloud, dict) and _integer(cloud.get('count'), 0)), 'cloud must give count >= 0'
        )
        need(m.get('thumbnail') is None or isinstance(m['thumbnail'], dict), 'thumbnail must be an object')
        view = m.get('initial_view')
        need(view is None or (isinstance(view, dict) and _integer(view.get('frame_id'))
             and _vector(view.get('position'), 3) and _vector(view.get('look_at'), 3)), 'initial_view must give frame_id, position and look_at')  # fmt: skip
        files = m.get('files')
        need(isinstance(files, dict), 'files must be an object')
        for member, entry in files.items():
            need(
                NAME.match(member) is not None and member != MANIFEST,
                'files lists a name that is not allowed: %r' % member,
            )
            need(isinstance(entry, dict) and _integer(entry.get('bytes'), 0)
                 and isinstance(entry.get('sha256'), str) and SHA256.match(entry['sha256']) is not None,
                 'files[%r] must give bytes and a lowercase hex sha256' % member)  # fmt: skip
        for member in REQUIRED:
            need(member in files, 'files must list %s' % member)
        for member, section in SECTIONS.items():
            need((member in files) == (m.get(section) is not None),
                 '%s and files[%r] must both be present or both absent' % (section, member))  # fmt: skip
        for member in sorted(set(self._sizes) - set(files) - {MANIFEST}):
            self._notes.append('member %s is not listed in the manifest and is ignored' % member)
        return m

    def _check_sizes(self):
        for member, entry in sorted(self.manifest['files'].items()):
            if member not in self._sizes:
                _fail('missing_member', 'manifest lists %s but the package does not contain it' % member)
            if self._sizes[member] != entry['bytes']:
                _fail(
                    'size_mismatch', '%s is %d bytes, manifest says %d' % (member, self._sizes[member], entry['bytes'])
                )

    def _ply(self, member, code):
        try:
            with self.open(member) as stream:
                return ply_header(stream, self._sizes[member])
        except (ValueError, UnicodeDecodeError) as error:
            _fail(code, '%s: %s' % (member, error))
        except zipfile.BadZipFile as error:
            _fail('bad_container', 'cannot read %s: %s' % (member, error))

    def _check_gaussians(self):
        count, properties, _ = self._ply(GAUSSIANS, 'bad_gaussians')
        try:
            degree = gaussian_sh_degree(properties)
        except ValueError as error:
            _fail('bad_gaussians', '%s: %s' % (GAUSSIANS, error))
        declared = self.manifest['gaussians']
        if count != declared['count'] or degree != declared['sh_degree']:
            _fail('bad_gaussians', '%s has %d Gaussians of SH degree %d; manifest says %d of degree %d'
                  % (GAUSSIANS, count, degree, declared['count'], declared['sh_degree']))  # fmt: skip

    def _check_cloud(self):
        count, properties, _ = self._ply(CLOUD, 'bad_cloud')
        kinds = dict(properties)
        if any(kinds.get(k) not in FLOAT32 for k in 'xyz') or any(
            kinds.get(k) not in UINT8 for k in ('red', 'green', 'blue')
        ):
            _fail('bad_cloud', '%s needs float32 x, y, z and uint8 red, green, blue' % CLOUD)
        if count != self.manifest['cloud']['count']:
            _fail('bad_cloud', '%s has %d points; manifest says %d' % (CLOUD, count, self.manifest['cloud']['count']))

    def _check_cameras(self):
        doc = self.read_json(CAMERAS, MAX_CAMERAS_BYTES)
        frames = doc.get('frames') if isinstance(doc, dict) else None
        if not isinstance(frames, list) or len(frames) != self.manifest['cameras']['count']:
            _fail(
                'bad_cameras', '%s must hold a frames list of %d entries' % (CAMERAS, self.manifest['cameras']['count'])
            )
        seen = set()
        for row in frames:
            frame_id = row.get('frame_id') if isinstance(row, dict) else None
            if not _integer(frame_id) or frame_id in seen:
                _fail('bad_cameras', 'every frame needs a unique integer frame_id (%r)' % (frame_id,))
            seen.add(frame_id)
            where = 'frame %d' % frame_id
            K, c2w = row.get('K'), row.get('c2w')
            if row.get('split') not in ('train', 'test') or not _integer(row.get('timestamp_ns', 0)):
                _fail('bad_cameras', '%s: split must be train or test, timestamp_ns (when present) an integer' % where)
            if not (_integer(row.get('width'), 1) and _integer(row.get('height'), 1)):
                _fail('bad_cameras', '%s: width and height must be positive integers' % where)
            if not (_matrix(K, 3, 3) and K[0][0] > 0 and K[1][1] > 0 and K[2] == [0, 0, 1]):
                _fail('bad_cameras', '%s: K must be a 3x3 pinhole matrix with positive focal lengths' % where)
            if not (_matrix(c2w, 4, 4) and c2w[3] == [0, 0, 0, 1]):
                _fail('bad_cameras', '%s: c2w must be a 4x4 matrix with last row 0 0 0 1' % where)
            R = [row_[:3] for row_ in c2w[:3]]
            gram = [[sum(R[k][i] * R[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
            det = (R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
                   + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]))  # fmt: skip
            if any(abs(gram[i][j] - (i == j)) > 1e-4 for i in range(3) for j in range(3)) or det <= 0:
                _fail('bad_cameras', '%s: the rotation part of c2w is not a proper rotation' % where)
        train = sum(row['split'] == 'train' for row in frames)
        declared = self.manifest['cameras'].get('train_count')
        if declared is not None and declared != train:
            _fail('bad_cameras', '%s has %d training frames; manifest says %r' % (CAMERAS, train, declared))
        view = self.manifest.get('initial_view')
        if view is not None and view['frame_id'] not in seen:
            _fail('bad_manifest', 'initial_view.frame_id %d is not a frame of %s' % (view['frame_id'], CAMERAS))
        return doc

    def _check_thumbnail(self):
        with self.open(THUMBNAIL) as stream:
            if stream.read(3) != b'\xff\xd8\xff':
                _fail('bad_thumbnail', '%s is not a JPEG file' % THUMBNAIL)

    def _hash(self, member):
        digest = hashlib.sha256()
        try:
            with self.open(member) as stream:
                for block in iter(lambda: stream.read(CHUNK), b''):
                    digest.update(block)
        except zipfile.BadZipFile as error:
            _fail('bad_container', 'cannot read %s: %s' % (member, error))
        return digest.hexdigest()

    def verify(self, hashes=True):
        """Every check of the protocol; `hashes=False` skips the SHA-256 pass over the members.
        Returns notes that do not make the package invalid; raises PackageError otherwise."""
        self._check_sizes()
        self._check_gaussians()
        self._check_cameras()
        if CLOUD in self.manifest['files']:
            self._check_cloud()
        if THUMBNAIL in self.manifest['files']:
            self._check_thumbnail()
        if hashes:
            for member, entry in sorted(self.manifest['files'].items()):
                if self._hash(member) != entry['sha256']:
                    _fail('hash_mismatch', 'SHA-256 of %s differs from the manifest' % member)
        return list(self._notes)

    def extract(self, member, destination):
        """Copy one listed member to `destination` (a new file), checking its size and SHA-256 on the way."""
        entry = self.manifest['files'].get(member)
        if entry is None:
            _fail('missing_member', '%s is not listed in the manifest' % member)
        destination = os.fspath(destination)
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        partial = destination + '.partial'
        digest, written = hashlib.sha256(), 0
        try:
            with self.open(member) as stream, open(partial, 'xb') as out:
                for block in iter(lambda: stream.read(CHUNK), b''):
                    digest.update(block)
                    written += len(block)
                    out.write(block)
            if written != entry['bytes']:
                _fail('size_mismatch', '%s is %d bytes, manifest says %d' % (member, written, entry['bytes']))
            if digest.hexdigest() != entry['sha256']:
                _fail('hash_mismatch', 'SHA-256 of %s differs from the manifest' % member)
            os.replace(partial, destination)
        except zipfile.BadZipFile as error:
            _fail('bad_container', 'cannot read %s: %s' % (member, error))
        finally:
            if os.path.exists(partial):
                os.unlink(partial)
        return destination

    def extract_all(self, directory):
        """Verified copy of the manifest and every listed member into a new or empty directory."""
        directory = os.fspath(directory)
        if os.path.exists(directory) and os.listdir(directory):
            raise FileExistsError('not empty: %s' % directory)
        self.verify(hashes=False)
        os.makedirs(directory, exist_ok=True)
        for member in sorted(self.manifest['files']):
            self.extract(member, os.path.join(directory, member))
        with self.open(MANIFEST) as stream, open(os.path.join(directory, MANIFEST), 'xb') as out:
            out.write(stream.read())
        return directory

    def summary(self):
        m = self.manifest
        return dict(
            package=self.path,
            format_version=m['format_version'],
            name=m['scene']['name'],
            scene_id=self.scene_id(),
            gaussians=m['gaussians']['count'],
            sh_degree=m['gaussians']['sh_degree'],
            cameras=m['cameras']['count'],
            scale_measured=m['scale']['measured'],
            up_reliable=m['up']['reliable'],
            warnings=[w['code'] for w in m['warnings']],
            import_args=self.import_args(),
            bytes=sum(entry['bytes'] for entry in m['files'].values()),
        )


def open_package(path):
    """Open a package (ZIP archive or directory) and check its manifest. Raises PackageError."""
    return ScenePackage(path)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description='Check or unpack a Fly2Twin scene package (.f2t).')
    commands = parser.add_subparsers(dest='command', required=True)
    for name, text in (('info', 'manifest summary, no hashing'), ('verify', 'all checks including SHA-256')):
        commands.add_parser(name, help=text).add_argument('package')
    extract = commands.add_parser('extract', help='verified extraction into a new or empty directory')
    extract.add_argument('package')
    extract.add_argument('directory')
    args = parser.parse_args(argv)
    try:
        with open_package(args.package) as package:
            if args.command == 'info':
                notes = list(package._notes)
            elif args.command == 'verify':
                notes = package.verify()
            else:
                package.extract_all(args.directory)
                notes = list(package._notes)
            result = dict(ok=True, **package.summary(), notes=notes)
            if args.command == 'extract':
                result['directory'] = args.directory
    except PackageError as error:
        print(json.dumps(dict(ok=False, code=error.code, message=error.message), ensure_ascii=False))
        return 1
    except OSError as error:
        print(json.dumps(dict(ok=False, code='io_error', message=str(error)), ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
