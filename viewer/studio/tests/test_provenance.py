import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
import urllib.request
from urllib.error import HTTPError
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import inspect_ply, ply_header, make_handler, ThreadingHTTPServer
from provenance_store import ProvenanceStore

class SourcesTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.cloud=self.root/'test.ply';self.sidecar=self.root/'sources.json'
        self.cloud.write_bytes(ply_header(4)+struct.pack('<fffBBBB',0,0,0,1,2,3,12)*2+struct.pack('<fffBBBB',1,1,1,4,5,6,13)*2)
        (self.root/'rgb.png').write_bytes(b'image fixture')
        self.doc=dict(schema='pointcloud-provenance/v1',point_count=4,pointcloud_sha256=hashlib.sha256(self.cloud.read_bytes()).hexdigest(),
          frame_index_meaning='zero based within window',runs=[[0,2,12,0],[2,2,13,0]],
          windows={'12':dict(original_frames=1,model_frames=1,excluded_prefix=0),'13':dict(original_frames=1,model_frames=21,excluded_prefix=20)},
          frames=[dict(window_id=12,frame_id=0,model_input_index=0,timestamp_ns='1788943476010485172',rgb_path='rgb.png'),dict(window_id=13,frame_id=0,model_input_index=20)])
        self.save()
    def tearDown(self):self.tmp.cleanup()
    def save(self):self.sidecar.write_text(json.dumps(self.doc))
    def store(self):return ProvenanceStore(self.sidecar,self.cloud,inspect_ply(self.cloud),12,'test')
    def test_invalid_labels(self):
        for mutate in [lambda d:d.update(point_count=3),lambda d:d.update(pointcloud_sha256='0'*64),
                       lambda d:d['runs'][1].__setitem__(0,1),lambda d:d['runs'][1].__setitem__(2,12),
                       lambda d:d['runs'][1].__setitem__(3,9),lambda d:d['frames'][0].update(timestamp_ns=123),
                       lambda d:d['frames'][1].update(model_input_index=0)]:
            original=json.dumps(self.doc);mutate(self.doc);self.save()
            with self.assertRaises(ValueError):self.store()
            self.doc=json.loads(original)
    def test_legacy_15byte_labels(self):
        header=ply_header(4).replace(b'property uchar window_id\n',b'')
        self.cloud.write_bytes(header+struct.pack('<fffBBB',1,2,3,40,50,60)*4)
        self.doc['pointcloud_sha256']=hashlib.sha256(self.cloud.read_bytes()).hexdigest()
        self.doc['runs']=[[0,4,12,0]];self.save()
        self.assertEqual(self.store().read()[0]['point_count'],4)
        self.doc['runs']=[[0,4,13,0]];self.save()
        with self.assertRaises(ValueError):self.store()
    def test_local_page_headers_on_both_services(self):
        from studio_server import make_studio_handler
        from http.client import HTTPConnection
        files = {'test': dict(path=self.cloud, info=inspect_ply(self.cloud), step=1,
                              window_id=12, provenance=self.store())}
        for handler in (make_handler({}, files), make_studio_handler({}, {'files': files})):
            with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
                thread = threading.Thread(target=server.serve_forever); thread.start()
                try:
                    host = f'localhost:{server.server_port}'
                    for route in ('/', '/api/catalog', '/cloud/test/full.ply', '/image/test/12/0'):
                        for headers, expected in (({'Host': host, 'Sec-Fetch-Site': 'cross-site'}, 200),
                                                  ({'Host': host, 'Origin': 'http://' + host}, 200),
                                                  ({'Host': 'invalid.example'}, 403),
                                                  ({'Host': host, 'Origin': 'https://invalid.example'}, 403)):
                            client = HTTPConnection('127.0.0.1', server.server_port)
                            try:
                                client.request('GET', route, headers=headers)
                                response = client.getresponse(); response.read()
                                self.assertEqual(response.status, expected, route)
                                self.assertEqual(response.getheader('Cross-Origin-Resource-Policy'), 'same-origin')
                            finally:
                                client.close()
                finally:
                    server.shutdown(); thread.join()

    def test_image_dirs_and_public_source(self):
        from types import SimpleNamespace
        from serve import load_catalog
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp); image = other / 'frame.png'; image.write_bytes(b'frame')
            link = self.root / 'linked.png'; link.symlink_to(image)
            args = SimpleNamespace(ply=None, config={'methods': [{'ply': str(self.cloud),
                'provenance': str(self.sidecar)}]}, up_axis=None, preview_points=100,
                default=None, provenance=None, no_provenance=False, cache_mib=10)
            for path in (str(image), '../' + other.name + '/frame.png', link.name):
                self.doc['frames'][0]['rgb_path'] = path; self.save()
                with self.assertRaisesRegex(ValueError, '许可目录'):
                    load_catalog(args)
            for key in ('cli', 'config'):
                args.image_dir = [tmp] if key == 'cli' else []
                args.config['image_dirs'] = [tmp] if key == 'config' else []
                catalog, files = load_catalog(args)
                self.assertNotIn(str(self.root), json.dumps(catalog))
                self.assertEqual(catalog['methods'][0]['source'], self.cloud.name)
                store = files['cloud_1']['provenance']
                self.assertEqual(store.checked_image(store.images[(12, 0)]), image)
            self.doc['frames'][0]['rgb_path'] = 'rgb.png'; self.save(); store = self.store()
            local = self.root / 'rgb.png'; local.unlink(); local.symlink_to(image)
            with self.assertRaisesRegex(ValueError, '许可目录'):
                store.checked_image(store.images[(12, 0)])

    def test_reordered_window_and_extra_column(self):
        header = ply_header(4).replace(b'property uchar window_id\n', b'').replace(
            b'property float x', b'property uchar window_id\nproperty float extra\nproperty float x')
        self.cloud.write_bytes(header + b''.join(struct.pack('<BffffBBB', w, 0, 1, 2, 3, 4, 5, 6)
                                                  for w in (12, 12, 13, 13)))
        self.doc['pointcloud_sha256'] = hashlib.sha256(self.cloud.read_bytes()).hexdigest(); self.save()
        self.assertEqual(self.store().read()[0]['point_count'], 4)
        self.doc['runs'][1][2] = 12; self.save()
        with self.assertRaisesRegex(ValueError, '点序'):
            self.store()

    def test_no_browser_summary_excludes_session_token(self):
        import subprocess
        from contextlib import ExitStack
        with ExitStack() as stack:
            ready = self.root / 'ready.json'
            proc = stack.enter_context(subprocess.Popen(
                [sys.executable, '-m', 'viewer', 'open', str(self.cloud), '--no-browser',
                 '--ready-file', str(ready)], cwd=Path(__file__).resolve().parents[3],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            try:
                summary = json.loads(proc.stdout.readline())
                session = json.loads(Path(summary['session']).read_text())
                self.assertEqual(summary, json.loads(ready.read_text()))
                self.assertEqual(set(summary), {'url', 'pid', 'layout', 'session', 'methods', 'assets', 'title'})
                self.assertNotIn(session['token'], json.dumps(summary))
                self.assertIn(session['token'], session['url'])
            finally:
                proc.terminate()
                _, errors = proc.communicate(timeout=10)
            self.assertIn(session['url'], errors)

    def test_binding_and_cache(self):
        store=self.store();doc,revision=store.read();self.assertIs(store.read()[0],doc)
        self.doc['frame_index_meaning']='revised description';self.save()
        self.assertNotEqual(store.read()[1],revision)
        with self.cloud.open('r+b') as f:f.seek(inspect_ply(self.cloud)['offset']);f.write(struct.pack('<f',9))
        with self.assertRaises(ValueError):store.read()
    def test_http_metadata_image_and_original_bytes(self):
        store=self.store();files={'test':dict(path=self.cloud,info=inspect_ply(self.cloud),step=3,window_id=12,provenance=store)}
        with ThreadingHTTPServer(('127.0.0.1',0),make_handler({},files)) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{server.server_port}'
            try:
                def fetch(path):
                    with urllib.request.urlopen(base+path) as r:return r.headers,r.read()
                headers,data=fetch('/cloud/test/full.ply');self.assertEqual(data,self.cloud.read_bytes())
                meta_headers,raw=fetch('/cloud/test/sources.json');meta=json.loads(raw)
                self.assertEqual(headers['X-Pointcloud-Revision'],meta_headers['X-Pointcloud-Revision'])
                self.assertNotIn('rgb_path',meta['frames'][0]);self.assertEqual(fetch(meta['frames'][0]['rgb_url'])[1],b'image fixture')
                for path in ['/image/test/13/0','/image/test/99/0','/image/test/../../etc/passwd']:
                    with self.assertRaises(HTTPError) as error:fetch(path)
                    self.assertEqual(error.exception.code,404)
                self.doc['point_count']=3;self.save()
                with self.assertRaises(HTTPError) as error:fetch('/cloud/test/full.ply')
                self.assertEqual(error.exception.code,409)
            finally:server.shutdown();thread.join()

if __name__=='__main__':unittest.main()
