import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pyproj import Transformer

from lidar_osm_3d import metres, smooth_flat_roofs
from lidar_surface import Surface, _minimum_clearance


class RoofRefinementTests(unittest.TestCase):
    def test_osm_lengths_and_unparsable_values(self):
        self.assertEqual(metres('10'), 10)
        self.assertAlmostEqual(metres('10 ft'), 3.048)
        self.assertIsNone(metres('3 levels'))
        self.assertIsNone(metres('-3'))

    def test_flat_roof_becomes_smoother_and_preserves_all_returns(self):
        rng = np.random.default_rng(34)
        x = np.linspace(500000, 500020, 21); y = np.linspace(3700000, 3700020, 21)
        xx, yy = np.meshgrid(x, y)
        z = 12 + rng.uniform(0, 2, xx.shape)
        surf = Surface(x, y, z, 0, 0, 0, True)
        px, py = np.meshgrid(np.linspace(500004, 500016, 20), np.linspace(3700004, 3700016, 20))
        roof = np.column_stack((px.ravel(), py.ravel(), 10 + rng.normal(0, .03, px.size)))
        ground = np.array([[500000,3700000,0], [500020,3700020,0]])
        points = np.concatenate((roof, ground)); groups = np.r_[np.full(len(roof),5), [1,1]]
        trans = Transformer.from_crs(32611,4326,always_xy=True)
        ring = [trans.transform(a,b) for a,b in [(500002,3700002),(500018,3700002),(500018,3700018),(500002,3700018),(500002,3700002)]]
        feature={'type':'Feature','id':'way/1','properties':{'tags':{'building':'yes','roof:shape':'flat','height':'10'}},'geometry':{'type':'Polygon','coordinates':[ring]}}
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'features.geojson';f.write_text(json.dumps({'type':'FeatureCollection','features':[feature]}))
            result=smooth_flat_roofs(surf,points,groups,f,'EPSG:32611')
        self.assertEqual(result['features_applied'],1)
        report=result['features'][0]
        self.assertLess(report['plane_residual_std_after_m'], report['plane_residual_std_before_m'])
        self.assertGreaterEqual(_minimum_clearance((x,y,surf.z),points),0)

    def test_height_conflict_prevents_roof_flattening(self):
        # A clearly inconsistent mapped height must not replace scanned elevations.
        rng = np.random.default_rng(4)
        x=np.linspace(500000,500020,21);y=np.linspace(3700000,3700020,21); z=np.full((21,21),15.)
        surf=Surface(x,y,z,0,0,0,True)
        px,py=np.meshgrid(np.linspace(500004,500016,20),np.linspace(3700004,3700016,20))
        roof=np.column_stack((px.ravel(),py.ravel(),10+rng.normal(0,.02,px.size)))
        ground=np.column_stack((px.ravel()[:20],py.ravel()[:20],np.zeros(20)))
        points=np.r_[roof,ground];groups=np.r_[np.full(len(roof),5),np.ones(20)]
        tr=Transformer.from_crs(32611,4326,always_xy=True)
        ring=[tr.transform(a,b) for a,b in [(500002,3700002),(500018,3700002),(500018,3700018),(500002,3700018),(500002,3700002)]]
        f={'type':'Feature','id':'way/2','properties':{'tags':{'building':'yes','roof:shape':'flat','height':'80'}},'geometry':{'type':'Polygon','coordinates':[ring]}}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'f.json';path.write_text(json.dumps({'type':'FeatureCollection','features':[f]}))
            result=smooth_flat_roofs(surf,points,groups,path,'EPSG:32611')
        self.assertEqual(result['features_applied'],0)
        self.assertEqual(result['skipped']['OSM height conflicts with LiDAR'],1)
        np.testing.assert_array_equal(surf.z,z)

class Classification3DTests(unittest.TestCase):
    def test_height_and_min_height_filter_unclassified_points(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from pyproj import CRS
        from lidar_infrastructure import classify_scan
        pts=np.array([[0,0,100],[.001,0,100],[.002,0,100],[.003,0,101],[.004,0,105],[.005,0,120]], dtype=float)
        scan=SimpleNamespace(crs=CRS.from_epsg(4326), points=pts, attributes={'classification_group':np.array([1,1,1,0,0,0])})
        feat={'properties':{'tags':{'building:part':'yes','height':'10','min_height':'4','roof:shape':'flat'}}}
        offsets=np.arange(7); matches=np.zeros(6,dtype=int)
        with patch('lidar_infrastructure.fetch_map',return_value=(b'<osm/>','saved')), patch('lidar_infrastructure.map_features',return_value=([feat],0)), patch('lidar_infrastructure.classify_points',return_value=(offsets,matches,'EPSG:32631')):
            cat,_,_,_,_,meta=classify_scan(scan)
        self.assertEqual(cat.tolist(),[1,1,1,0,3,0])
        self.assertEqual(meta['height_check_grounded_features'],1)

    def test_surface_cli_with_preprocessed_3d_features(self):
        import subprocess
        import sys
        import laspy
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); xx,yy=np.meshgrid(np.linspace(500000,500020,21),np.linspace(3700000,3700020,21))
            roof=(xx > 500004) & (xx < 500016) & (yy > 3700004) & (yy < 3700016)
            pts=np.column_stack((xx.ravel(),yy.ravel(),np.where(roof,10,0).ravel()))
            groups=np.where(roof.ravel(),5,1).astype(np.uint8)
            np.savez(root/'points.npz',points=pts,classification_group=groups)
            (root/'metadata.json').write_text(json.dumps({'crs':'EPSG:32611'}))
            t=Transformer.from_crs(32611,4326,always_xy=True)
            ring=[t.transform(a,b) for a,b in [(500003,3700003),(500017,3700003),(500017,3700017),(500003,3700017),(500003,3700003)]]
            f={'type':'Feature','id':'way/3','properties':{'tags':{'building':'yes','roof:shape':'flat'}},'geometry':{'type':'Polygon','coordinates':[ring]}}
            (root/'osm_features.geojson').write_text(json.dumps({'type':'FeatureCollection','features':[f]}))
            command=Path(__file__).resolve().parents[1]/'lidar_surface.py'
            result=subprocess.run([sys.executable,str(command),str(root/'points.npz'),'--osm-refine','--resolution','21','--side-suction','0','--output-dir',str(root/'surface')],capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr)
            meta=json.loads((root/'surface'/'surface_metadata.json').read_text())
            self.assertEqual(meta['osm_3d_refinement']['features_examined'],1)
            self.assertGreaterEqual(meta['osm_3d_refinement']['stl_minimum_clearance_m'],0)
            self.assertTrue((root/'surface'/'surface.stl').is_file())
