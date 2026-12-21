"""用标准库生成小型表面包，检查工作台输入和仅限登记文件的 HTTP 边界。"""
import contextlib
import io
import json
import struct
import tempfile
import threading
import unittest
import urllib.error
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

from viewer.studio import studio_cli, studio_control, studio_server
from viewer.studio.tests.test_studio_catalog import fetch, write_scene


def npy(dtype, shape, data, fortran=False):
    header = repr(dict(descr=dtype, fortran_order=fortran, shape=shape)).encode('ascii')
    header += b' ' * (-(11 + len(header)) % 64) + b'\n'
    return b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header + data


def triangle(rgb=False):
    color = 'property uchar red\nproperty uchar green\nproperty uchar blue\n' if rgb else ''
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex 3\n'
              'property float x\nproperty float y\nproperty float z\n' + color +
              'element face 1\nproperty list uchar int vertex_indices\nend_header\n')
    vertices = b''.join(struct.pack('<3f', *v) + (b'\x01\x02\x03' if rgb else b'')
                        for v in ((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    return header.encode('ascii') + vertices + struct.pack('<Biii', 3, 0, 1, 2)


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.package = self.root / 'sample'
        self.package.mkdir()
        self.doc = dict(version=3, units='m', camera='OpenCV C2W, integer pixel centres',
                        resolution=[640, 480], K=[[500, 0, 333], [0, 510, 243], [0, 0, 1]],
                        mesh_vertices=3, mesh_faces=1, patch_count=1, queries=2, route_count=1,
                        sha256={'../ignore': 'not a path to follow'}, name='/private/source')
        self.manifest = self.package / 'manifest.json'
        self.manifest.write_text(json.dumps(self.doc))
        self.mesh = self.package / 'surface.ply'
        self.mesh.write_bytes(triangle())
        self.patches = self.package / 'patches.npy'
        self.patches.write_bytes(npy('<f4', (1, 22), bytes(88)))
        self.pose = [0, -1, 0, 1, 1, 0, 0, 2, 0, 0, 1, 3, 0, 0, 0, 1]
        self.write_poses()

    def write_poses(self, frame=None, extra=None):
        with zipfile.ZipFile(self.package / 'poses.npz', 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('c2w.npy', npy('<f8', (2, 4, 4), struct.pack('<32d', *(self.pose * 2))))
            archive.writestr('frame.npy', frame or npy('<i8', (2,), struct.pack('<qq', 50, 21)))
            if extra:
                archive.writestr(extra, b'unexpected')

    def test_queries_are_not_training_cameras(self):
        catalog, resources = studio_server.build_catalog(self.package)
        self.assertEqual(catalog['methods'], [])
        self.assertNotIn(str(self.root), json.dumps(catalog))
        self.assertNotIn('/private', json.dumps(catalog))
        asset, = catalog['assets']
        self.assertNotIn('points', asset)
        self.assertNotIn('manifest', asset)
        self.assertEqual((asset['units'], asset['id']), ('m', catalog['default']))
        s = asset['surface']
        self.assertEqual((s['vertices'], s['faces'], s['patchCount'], s['routeCount']), (3, 1, 1, 1))
        self.assertEqual((s['K'], s['resolution'], s['upAxis']), (self.doc['K'], [640, 480], 'z'))
        self.assertEqual([q['frame'] for q in s['queries']], [50, 21])
        self.assertEqual(s['queries'][1]['c2w'], [self.pose[i:i+4] for i in range(0, 16, 4)])
        self.assertEqual(set(resources['surfaces']), {s['mesh'], s['patches']})

    def test_mesh_only_does_not_load_adjacent_package(self):
        self.manifest.write_text('not JSON')
        for rgb in (False, True):
            self.mesh.write_bytes(triangle(rgb))
            catalog, resources = studio_server.build_catalog(self.mesh, labels=['三角形'])
            asset, = catalog['assets']
            self.assertEqual((asset['title'], asset['units']), ('三角形', 'unknown'))
            s = asset['surface']
            self.assertEqual((s['patches'], s['patchCount'], s['K'], s['resolution'],
                              s['routeCount'], s['queries']), (None, 0, None, None, 0, []))
            self.assertEqual(list(resources['surfaces']), [s['mesh']])
            self.assertEqual(catalog['methods'], [])

    def test_mixed_catalog_and_cli(self):
        scene = write_scene(self.root / 'export')
        catalog, _ = studio_server.build_catalog([self.package, scene / 'cloud.ply', self.mesh, scene])
        assets = catalog['assets']
        self.assertEqual(len({a['id'] for a in assets}), 4)
        self.assertEqual(catalog['default'], assets[0]['id'])
        self.assertIn('surface', assets[0])
        self.assertIn('points', assets[1])
        self.assertIn('surface', assets[2])
        self.assertTrue(assets[3]['manifest'])
        for rep in ('plane', 'mesh'):
            args = {'representation': rep}
            self.assertEqual(studio_control.validate_args('select', args), args)
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(studio_cli.main(['inspect', str(self.package)]), 0)
        self.assertIn('三角网格', stdout.getvalue())
        self.assertIn('2 个查询机位', stdout.getvalue())

    def test_manifest_and_counts_must_agree(self):
        for key, value in [('version', 2), ('camera', 'w2c'), ('units', 'unknown'), ('K', [[1]]),
                           ('resolution', [1, False]), ('route_count', 3), ('queries', 3),
                           ('mesh_vertices', 4), ('mesh_faces', True), ('patch_count', 2)]:
            self.manifest.write_text(json.dumps({**self.doc, key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                studio_server.build_catalog(self.package)

    def test_bad_mesh_header_or_length(self):
        for bad in [triangle()[:-1], triangle() + b'x', triangle().replace(b'face 1', b'face 0'),
                    triangle().replace(b'uchar int', b'int int'), triangle().replace(b'float x', b'float y'),
                    triangle().replace(b'binary_little_endian', b'ascii')]:
            self.mesh.write_bytes(bad)
            with self.assertRaises(ValueError):
                studio_server.build_catalog(self.mesh)

    def test_metadata_limits(self):
        self.manifest.write_text(json.dumps(self.doc) + ' ' * 65536)
        with self.assertRaisesRegex(ValueError, '65536'):
            studio_server.build_catalog(self.package)
        self.manifest.write_text(json.dumps(self.doc))
        self.mesh.write_bytes(triangle().replace(b'element vertex', b'comment ' + b'x' * 65536 + b'\nelement vertex'))
        with self.assertRaisesRegex(ValueError, '64 KiB'):
            studio_server.build_catalog(self.package)

    def test_invalid_npy_and_zip(self):
        for bad in [npy('|O', (1, 22), bytes(88)), npy('<f4', (1, 22), bytes(88), True),
                    npy('<f4', (22, 1), bytes(88)), npy('<f4', (1, 22), bytes(87)),
                    b'\x93NUMPY\x02\x00\xff\xff\xff\xff', b'not an array']:
            self.patches.write_bytes(bad)
            with self.assertRaises(ValueError):
                studio_server.build_catalog(self.package)
        self.patches.write_bytes(npy('<f4', (1, 22), bytes(88)))
        for bad in [npy('|O', (2,), bytes(16)), npy('<i8', (2,), bytes(16 * 1024)), b'not an array']:
            self.write_poses(frame=bad)
            with self.assertRaises(ValueError):
                studio_server.build_catalog(self.package)
        self.write_poses(extra='../extra.npy')
        with self.assertRaises(ValueError):
            studio_server.build_catalog(self.package)
        (self.package / 'poses.npz').write_bytes(b'not a zip')
        with self.assertRaises(ValueError):
            studio_server.build_catalog(self.package)

    def test_invalid_camera(self):
        for index, value in [(10, -1), (15, 0), (3, float('nan')), (5, 0.2)]:
            old = self.pose[index]
            self.pose[index] = value
            self.write_poses()
            with self.assertRaises(ValueError):
                studio_server.build_catalog(self.package)
            self.pose[index] = old

    def test_http_allowlist_and_link_replacement(self):
        # 包自带脚本和同名页面绝不能转发或执行。
        (self.package / 'player.py').write_text('raise RuntimeError()')
        (self.package / 'scene.json').write_text('not an export')
        (self.package / 'surface.mjs').write_text('not the viewer')
        web = self.root / 'web'
        web.mkdir()
        modules = ('surface.html', 'surface.mjs', 'surface-core.mjs', 'surface-render.mjs')
        for name in modules:
            (web / name).write_bytes(b'studio')
        catalog, resources = studio_server.build_catalog(self.package, web_root=web)
        handler = studio_server.make_studio_handler(catalog, resources)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f'http://127.0.0.1:{server.server_port}'
        surface = json.loads(fetch(base, '/api/catalog')[2])['assets'][0]['surface']
        for name in modules:
            self.assertEqual(fetch(base, '/' + name)[2], b'studio')
        for url, path in [(surface['mesh'], self.mesh), (surface['patches'], self.patches)]:
            self.assertEqual(fetch(base, url)[2], path.read_bytes())
            _, headers, body = fetch(base, url, 'HEAD')
            self.assertEqual((int(headers['Content-Length']), body), (path.stat().st_size, b''))
            self.assertEqual(headers['Content-Type'], 'application/octet-stream')
        prefix = surface['mesh'].rsplit('/', 1)[0] + '/'
        for name in ('player.py', 'manifest.json', 'poses.npz', 'surface.mjs', '../surface.ply',
                     '%2e%2e%2fsurface.ply', 'surface.ply/../player.py'):
            with self.assertRaises(urllib.error.HTTPError) as caught:
                fetch(base, prefix + name)
            self.assertEqual(caught.exception.code, 404)
        self.patches.write_bytes(b'changed')
        with self.assertRaises(urllib.error.HTTPError) as caught:
            fetch(base, surface['patches'])
        self.assertEqual(caught.exception.code, 409)
        other = self.root / 'outside.ply'
        other.write_bytes(triangle())
        self.mesh.unlink()
        try:
            self.mesh.symlink_to(other)
        except OSError:
            self.skipTest('系统不支持创建符号链接')
        with self.assertRaises(urllib.error.HTTPError) as caught:
            fetch(base, surface['mesh'])
        self.assertEqual(caught.exception.code, 404)
        with self.assertRaisesRegex(ValueError, '普通文件'):
            studio_server.build_catalog(self.package)
