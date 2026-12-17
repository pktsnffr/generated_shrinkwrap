import json,tempfile,unittest
from pathlib import Path
from lidar_usgs import discovery_plan

class USGSPlanTests(unittest.TestCase):
    def metadata(self,root):
        p=root/'metadata.json';p.write_text(json.dumps({'crs':'EPSG:3857','bounds':{'min':[0,0,0],'max':[100,100,20]}}));return p
    def test_full_density_crop_preserves_source_precision_without_fusing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=self.metadata(root);calls=[]
            def fetch(url,cache):
                calls.append(url)
                if url.endswith('ept.json'):
                    return {'srs':{'horizontal':3857},'bounds':[0,0,-10,200,200,100],'schema':[{'name':c,'scale':.001,'offset':123.456} for c in 'XYZ'],'points':10000}
                return {'total':1,'items':[{'title':'sample','downloadURL':'https://example.org/tile.laz'}]}
            result=discovery_plan(p,root/'out',ept_url='https://example.org/ept.json',fetch=fetch)
            self.assertFalse(result['approved_for_fusion']);self.assertEqual(len(calls),2)
            stages=json.loads((root/'out/crop-pipeline.json').read_text())['pipeline']
            self.assertEqual(stages[0]['resolution'],0)
            self.assertEqual(stages[1]['scale_z'],.001);self.assertEqual(stages[1]['offset_z'],123.456)
            self.assertNotIn('forward',stages[1]);self.assertEqual(stages[1]['extra_dims'],'all')
    def test_incomplete_listing_is_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);r=discovery_plan(self.metadata(root),root/'out',fetch=lambda *args:{'total':101,'items':[]})
            self.assertFalse(r['listing_complete']);self.assertFalse((root/'out/crop-pipeline.json').exists())
    def test_missing_vertical_precision_does_not_produce_crop(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=self.metadata(root)
            def fetch(url,cache):
                return {'srs':{'horizontal':3857},'schema':[]} if url.endswith('ept.json') else {'total':0,'items':[]}
            with self.assertRaisesRegex(ValueError,'scales'):discovery_plan(p,root/'out',ept_url='https://example.org/ept.json',fetch=fetch)

    def test_metadata_cache_avoids_repeated_requests(self):
        from io import BytesIO
        from unittest.mock import patch
        from lidar_usgs import cached_json
        with tempfile.TemporaryDirectory() as d,patch('lidar_usgs.urlopen',return_value=BytesIO(b'{"items":[]}')) as fetch:
            first=cached_json('https://example.org/products',d)
            second=cached_json('https://example.org/products',d)
            self.assertEqual(first,second);self.assertEqual(fetch.call_count,1)
