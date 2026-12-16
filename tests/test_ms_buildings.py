import csv
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import laspy
import numpy as np
from pyproj import CRS, Transformer
from lidar_ms_buildings import quadkeys, load_buildings, topdown_labels
from lidar_preprocess import preprocess


def polygon(x0,y0,x1,y1):
    return {'type':'Polygon','coordinates':[[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]]]}


class MicrosoftBuildingsTests(unittest.TestCase):
    def test_quadkeys_and_coverage_boundary(self):
        self.assertEqual(quadkeys((-118.2021,33.7662,-118.1976,33.7689)),['023012311'])
        self.assertEqual(len(quadkeys((-0.1,-0.1,0.1,0.1))),4)
        near_boundary=(-0.0001,33.7,-0.00005,33.701)
        self.assertEqual(len(quadkeys(near_boundary,margin_m=0)),1)
        self.assertEqual(len(quadkeys(near_boundary,margin_m=100)),2)
        with self.assertRaisesRegex(ValueError,'non-wrapping'):
            quadkeys((179,0,-179,1))

    def test_microsoft_priority_and_osm_fallback_preserve_las(self):
        scan=SimpleNamespace(crs=CRS.from_epsg(4326),points=np.array([[0.,0.,1.],[.01,0.,1.],[.02,0.,1.]]),attributes={'classification_group':np.array([1,1,4])})
        osm_features=[{'geometry':polygon(-.001,-.001,.011,.001),'properties':{'tags':{'building':'yes'}}}]
        osm=(np.array([4,4,2]),np.array([0,1,2,2]),np.array([0,0]),osm_features)
        ms=[{'geometry':polygon(-.001,-.001,.001,.001)}]
        with patch('lidar_ms_buildings.POINT_BATCH',1):
            classes,sources=topdown_labels(scan,ms,osm)
        self.assertEqual(sources.tolist(),[2,1,0])
        self.assertEqual(classes.tolist(),[3,3,2])
        self.assertEqual(scan.attributes['classification_group'].tolist(),[1,1,4])

    def test_local_catalog_fetch_multiple_partitions_and_missing_tiles(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); bounds=(-118.2021,33.7662,-118.1976,33.7689)
            a={'type':'Feature','geometry':polygon(-118.201,33.767,-118.2,33.768),'properties':{'height':5}}
            b={'type':'Feature','geometry':polygon(-118.3,33.7,-118.29,33.71),'properties':{}}
            data=root/'data.gz'
            with gzip.open(data,'wt') as f:
                for x in (a,a,b): f.write(json.dumps(x)+'\n')
            index=root/'index.csv'
            with index.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['Location','QuadKey','Url']);w.writerow(['USA','023012311',str(data)])
            scan=SimpleNamespace(crs=CRS.from_epsg(4326),points=np.array([[bounds[0],bounds[1],0],[bounds[2],bounds[3],0]]))
            with patch('lidar_ms_buildings.urlopen',side_effect=AssertionError('unexpected network')):
                feats,meta=load_buildings(scan,index=index,cache=root/'cache')
            self.assertEqual(len(feats),1)
            self.assertEqual(meta['missing_quadkeys'],[])
            self.assertEqual(feats[0]['properties']['height'],5)
            index.write_text('Location,QuadKey,Url\n')
            feats,meta=load_buildings(scan,index=index,cache=root/'cache')
            self.assertEqual(feats,[]);self.assertEqual(meta['missing_quadkeys'],['023012311'])

    def test_preprocess_offline_microsoft_and_osm_with_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); source=root/'scan.laz'; out=root/'out'
            h=laspy.LasHeader(point_format=3,version='1.2');h.add_crs(CRS.from_epsg(32611));h.offsets=[500000,3700000,0]
            a=laspy.LasData(h);a.x=np.array([500001,500002,500001,500002]);a.y=np.array([3700001,3700001,3700002,3700002]);a.z=np.array([1,2,3,4]);a.classification=[2,1,5,2];a.write(source)
            tr=Transformer.from_crs(32611,4326,always_xy=True)
            w,s=tr.transform(500000.5,3700000.5);e,n=tr.transform(500001.5,3700001.5)
            feature={'type':'Feature','geometry':polygon(w,s,e,n),'properties':{'height':3}}
            data=root/'data.gz'
            with gzip.open(data,'wt') as f:f.write(json.dumps(feature)+'\n')
            keys=quadkeys(tr.transform_bounds(500001,3700001,500002,3700002))
            index=root/'index.csv'
            with index.open('w',newline='') as f:
                writer=csv.writer(f);writer.writerow(['Location','QuadKey','Url'])
                for key in keys:writer.writerow(['USA',key,str(data)])
            xml=root/'osm.xml';xml.write_text('<osm/>')
            meta=preprocess(source,out,grid_size=8,osm_xml=xml,ms_buildings=True,ms_index=index,ms_cache=root/'cache',classification_previews=True)
            with np.load(out/'points.npz') as p:
                self.assertEqual(p['topdown_building_source'].tolist(),[2,0,0,0])
                self.assertEqual(p['classification'].tolist(),[2,1,5,2])
                self.assertEqual(p['infrastructure_class'].tolist(),[1,0,2,1])
            self.assertEqual(meta['microsoft_buildings']['feature_count'],1)
            for name in ('building_topdown.png','building_source.npz','microsoft_buildings.geojson'):
                self.assertTrue((out/name).is_file())

    def test_microsoft_failure_can_use_osm_and_previews_are_optional(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); source=root/'scan.laz';out=root/'out'
            h=laspy.LasHeader(point_format=3,version='1.2');h.add_crs(CRS.from_epsg(32611));h.offsets=[500000,3700000,0]
            a=laspy.LasData(h);a.x=np.array([500001,500002,500001,500002]);a.y=np.array([3700001,3700001,3700002,3700002]);a.z=np.array([1,2,3,4]);a.classification=[2,1,5,2];a.write(source)
            xml=root/'osm.xml';xml.write_text('<osm/>')
            with patch('lidar_ms_buildings.load_buildings',side_effect=OSError('network down')):
                meta=preprocess(source,out,grid_size=8,osm_xml=xml,ms_buildings=True,ms_allow_osm_fallback=True)
            self.assertEqual(meta['microsoft_buildings']['fallback'],'OSM')
            self.assertTrue(any('network down' in x for x in meta['warnings']))
            self.assertFalse((out/'classification.png').exists())
            self.assertFalse((out/'classification_contour.png').exists())
            self.assertFalse((out/'building_topdown.png').exists())
            self.assertTrue((out/'microsoft_buildings.geojson').exists())
            with np.load(out/'points.npz') as p:self.assertEqual(p['classification'].tolist(),[2,1,5,2])

    def test_osm_network_failure_does_not_block_microsoft(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); source=root/'scan.laz';out=root/'out'
            h=laspy.LasHeader(point_format=3,version='1.2');h.add_crs(CRS.from_epsg(32611));h.offsets=[500000,3700000,0]
            a=laspy.LasData(h);a.x=np.array([500001,500002,500001,500002]);a.y=np.array([3700001,3700001,3700002,3700002]);a.z=np.array([1,2,3,4]);a.classification=[2,1,5,2];a.write(source)
            with patch('lidar_infrastructure.classify_scan',side_effect=OSError('OSM down')), patch('lidar_ms_buildings.load_buildings',return_value=([],{'missing_quadkeys':[],'feature_count':0})):
                meta=preprocess(source,out,grid_size=8,osm=True,ms_buildings=True,osm_optional=True)
            self.assertTrue(any('OSM down' in x for x in meta['warnings']))
            self.assertFalse((out/'osm_raw.xml').exists())
            self.assertTrue((out/'microsoft_buildings.geojson').exists())

if __name__=='__main__':unittest.main()
