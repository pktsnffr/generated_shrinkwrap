import unittest
from lidar_osm_align import map_features


class OSMFeaturesTest(unittest.TestCase):
    def test_closed_building_and_road_keep_tags_and_topology(self):
        data = b'''<osm><node id="1" lon="0" lat="0"/><node id="2" lon="1" lat="0"/><node id="3" lon="1" lat="1"/><way id="4"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="1"/><tag k="building" v="warehouse"/></way><way id="5"><nd ref="1"/><nd ref="2"/><tag k="highway" v="service"/></way><relation id="6"><tag k="building" v="yes"/></relation></osm>'''
        features, relations = map_features(data)
        self.assertEqual(relations, 1)
        self.assertEqual([f['geometry']['type'] for f in features], ['Polygon', 'LineString'])
        self.assertEqual(features[0]['properties']['tags']['building'], 'warehouse')
        self.assertEqual(features[1]['id'], 'way/5')


if __name__ == '__main__':
    unittest.main()

class PointMatchingTest(unittest.TestCase):
    def test_overlapping_polygon_and_sidewalk_preserve_las_class_and_tags(self):
        import numpy as np
        import laspy
        from pyproj import CRS, Transformer
        from lidar_osm_align import classify_points, label
        header = laspy.LasHeader(point_format=3, version='1.2')
        header.add_crs(CRS.from_epsg(32611))
        las = laspy.LasData(header)
        x, y = Transformer.from_crs(4326, 32611, always_xy=True).transform(-118.2, 33.767)
        las.x = [x, x + 20]; las.y = [y, y]; las.z = [5, 6]
        las.classification = [2, 7]
        data = b'''<osm><node id="1" lon="-118.2001" lat="33.7669"/><node id="2" lon="-118.1999" lat="33.7669"/><node id="3" lon="-118.1999" lat="33.7671"/><node id="4" lon="-118.2001" lat="33.7671"/><node id="5" lon="-118.20005" lat="33.767"/><node id="6" lon="-118.19995" lat="33.767"/><way id="7"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/><tag k="building" v="yes"/></way><way id="8"><nd ref="5"/><nd ref="6"/><tag k="highway" v="footway"/><tag k="footway" v="sidewalk"/><tag k="bridge" v="yes"/></way></osm>'''
        features, _ = map_features(data)
        offsets, matches, _ = classify_points(las, header.parse_crs(), features, (-118.201,33.766,-118.199,33.768), 2, 1)
        self.assertEqual(offsets.tolist(), [0, 2, 2])
        tags = [features[i]['properties']['tags'] for i in matches]
        self.assertIn('bridge', [label(t) for t in tags])
        self.assertTrue(any(t.get('bridge') == 'yes' for t in tags))
        np.testing.assert_array_equal(las.classification, [2, 7])

class InfrastructureTest(unittest.TestCase):
    def test_categories_and_las_precedence(self):
        import numpy as np
        from unittest.mock import patch
        from types import SimpleNamespace
        from pyproj import CRS
        from lidar_infrastructure import classify_scan, osm_category
        self.assertEqual(osm_category({'highway': 'footway', 'footway':'sidewalk'}), 4)
        self.assertEqual(osm_category({'highway':'primary', 'bridge':'yes'}), 6)
        self.assertEqual(osm_category({'building':'warehouse'}), 3)
        self.assertEqual(osm_category({'waterway':'river'}), 5)
        features = [{'properties': {'tags': {'building':'yes'}}}, {'properties': {'tags': {'highway':'primary'}}}]
        scan = SimpleNamespace(crs=CRS.from_epsg(4326), points=np.array([[0.,0.,0.],[.001,.001,1.],[.002,.002,2.],[.003,.003,3.]]), attributes={'classification_group': np.array([1,0,4,1])})
        # Building intersects ground, unknown, vegetation; road intersects ground.
        offsets=np.array([0,1,2,3,4]); matches=np.array([0,0,0,1])
        with patch('lidar_infrastructure.fetch_map', return_value=(b'<osm/>','offline')), patch('lidar_infrastructure.map_features', return_value=(features,0)), patch('lidar_infrastructure.classify_points', return_value=(offsets,matches,'EPSG:32631')):
            result=classify_scan(scan)
        self.assertEqual(result[0].tolist(), [1,3,2,4])
        self.assertEqual(result[2].tolist(), [0,0,0,1])

    def test_existing_xml_avoids_network_and_checks_coverage(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from lidar_infrastructure import fetch_map
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'map.xml'
            path.write_text('<osm><bounds minlon="0" minlat="0" maxlon="1" maxlat="1"/></osm>')
            with patch('lidar_infrastructure.urlopen', side_effect=AssertionError('network')):
                self.assertEqual(fetch_map((.1,.1,.9,.9),path)[0],path.read_bytes())
                with self.assertRaisesRegex(ValueError, 'do not cover'):
                    fetch_map((.1,.1,1.1,.9),path)

    def test_preprocessing_exports_categories_and_osm_features(self):
        import json
        import tempfile
        import numpy as np
        import laspy
        from pathlib import Path
        from pyproj import CRS
        from lidar_preprocess import preprocess
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder); source=folder/'scan.laz'; xml=folder/'osm.xml'; out=folder/'out'
            h=laspy.LasHeader(point_format=3,version='1.2'); h.add_crs(CRS.from_epsg(32611)); h.offsets=[500000, 3700000, 0]
            las=laspy.LasData(h); las.x=np.array([500001,500002,500001,500002]); las.y=np.array([3700001,3700001,3700002,3700002]); las.z=np.array([1,2,3,4]); las.classification=[2,1,5,2]; las.write(source)
            xml.write_text('<osm/>')
            metadata=preprocess(source,out,grid_size=8,osm_xml=xml)
            with np.load(out/'points.npz') as data:
                self.assertEqual(data['classification'].tolist(),[2,1,5,2])
                self.assertEqual(data['infrastructure_class'].tolist(),[1,0,2,1])
                self.assertEqual(data['osm_offsets'].tolist(),[0,0,0,0,0])
            self.assertEqual(metadata['infrastructure']['matched_points'],0)
            self.assertEqual(json.loads((out/'osm_features.geojson').read_text())['features'],[])
