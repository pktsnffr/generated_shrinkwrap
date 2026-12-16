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
        self.assertIn('highway=footway + footway=sidewalk', [label(t) for t in tags])
        self.assertTrue(any(t.get('bridge') == 'yes' for t in tags))
        np.testing.assert_array_equal(las.classification, [2, 7])
