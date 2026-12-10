import copy
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import read_trajectory, trajectory_counts, load_catalog, make_handler, ThreadingHTTPServer, ply_header

class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.doc={'label':'test','coordinate_system':'ply','tracks':[
            {'id':'component_343','color':'#00e5ff','points':[[1,2,3],[4,5,6]],'frame_ids':[342,343]},
            {'id':'component_999','points':[[7,8,9]],'frame_ids':[999]}]}
        self.path=self.root/'trajectory.json'; self.save()
        # Legacy 15-byte format: trajectory must not change transfer logic.
        self.cloud=self.root/'cloud.ply'
        self.payload=struct.pack('<fffBBB',1,2,3,4,5,6)
        self.cloud.write_bytes(ply_header(1).replace(b'property uchar window_id\n',b'')+self.payload)
        self.config=self.root/'config.json'
        self.config.write_text(json.dumps({'methods':[{'id':'test','ply':'cloud.ply','trajectory':'trajectory.json','window_id':0}, {'id':'legacy','ply':'cloud.ply'}]}))
        self.args=SimpleNamespace(ply=None,label=None,config=str(self.config),provenance=None,up_axis=None,preview_points=100,no_provenance=True,default=None,cache_mib=0)
    def tearDown(self): self.tmp.cleanup()
    def save(self): self.path.write_text(json.dumps(self.doc))
    def test_validation(self):
        self.assertEqual(trajectory_counts(read_trajectory(self.path)),{'points':3,'segments':1,'tracks':2})
        original=copy.deepcopy(self.doc)
        for mutate in [lambda d:d.update(coordinate_system='world'),lambda d:d['tracks'][0].update(color='cyan'),lambda d:d['tracks'][0].update(points=[]),lambda d:d['tracks'][0].update(frame_ids=[0]),lambda d:d['tracks'][1].update(id='component_343'),lambda d:d['tracks'][0]['points'][0].__setitem__(0,float('nan')),lambda d:d['tracks'][0]['points'][0].__setitem__(0,True)]:
            self.doc=copy.deepcopy(original);mutate(self.doc);self.save()
            with self.assertRaises(ValueError): read_trajectory(self.path)
    def test_routes_and_legacy_format(self):
        catalog,files=load_catalog(self.args)
        self.assertEqual(catalog['methods'][0]['trajectory_counts'],{'points':3,'segments':1,'tracks':2})
        self.assertNotIn('trajectory',catalog['methods'][1])
        self.assertFalse(catalog['methods'][0]['native_window_ids'])
        self.cloud.write_bytes(ply_header(1)+self.payload+b'\x00')
        native_catalog,_=load_catalog(self.args)
        self.assertTrue(native_catalog['methods'][0]['native_window_ids'])
        self.cloud.write_bytes(ply_header(1).replace(b'property uchar window_id\n',b'')+self.payload)
        with ThreadingHTTPServer(('127.0.0.1',0),make_handler(catalog,files)) as http:
            thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
            base=f'http://127.0.0.1:{http.server_port}'
            try:
                with urlopen(base+'/cloud/test/trajectory.json') as response: self.assertEqual(json.load(response),self.doc)
                with urlopen(Request(base+'/cloud/test/trajectory.json',method='HEAD')) as response: self.assertEqual(response.read(),b'')
                with urlopen(base+'/trajectory-core.mjs') as response: self.assertIn(b'prepareTrajectory',response.read())
                for name in ('full','preview'):
                    with urlopen(base+f'/cloud/test/{name}.ply') as response: self.assertEqual(response.read(),ply_header(1)+self.payload+b'\x00')
                with self.assertRaises(HTTPError) as error: urlopen(base+'/cloud/legacy/trajectory.json')
                self.assertEqual(error.exception.code,404)
                self.doc['label']='changed';self.save()
                with self.assertRaises(HTTPError) as error: urlopen(base+'/cloud/test/trajectory.json')
                self.assertEqual(error.exception.code,409)
            finally: http.shutdown();thread.join()

if __name__=='__main__': unittest.main()
