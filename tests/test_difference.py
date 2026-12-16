import json
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
from lidar_difference import compare_points, difference_map
from lidar_surface import write_stl_facets

class DifferenceTests(unittest.TestCase):
    def test_topmost_surface_and_missing_point(self):
        triangle=np.array([[0.,0.,2.],[2.,0.,2.],[0.,2.,2.]])
        upper=triangle.copy();upper[:,2]=5
        points=np.array([[.2,.2,7],[.3,.3,1],[3.,3.,2.]])
        r=compare_points(points,np.array([triangle,upper]),batch=1)
        np.testing.assert_allclose(r[:2],[2,-4]);self.assertTrue(np.isnan(r[2]))

    def test_exported_stl_and_noise_are_reported(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);stl=root/'surface.stl';metadata=root/'surface.json';p=root/'points.npz'
            facets=np.array([[[0,0,1],[2,0,1],[2,2,1]],[[0,0,1],[2,2,1],[0,2,1]]],dtype=np.float32)
            with stl.open('wb') as f:
                f.write(b' '.ljust(80,b' '));f.write(struct.pack('<I',2));write_stl_facets(f,facets)
            metadata.write_text(json.dumps({'mesh_origin':[500000,3700000,100]}))
            points=np.array([[500000.5,3700000.5,102],[500001.5,3700000.5,100],[500001,3700001,200],[500003,3700003,100]])
            np.savez(p,points=points,classification_group=[0,1,6,0])
            m=difference_map(p,stl,metadata,root/'result',grid_size=8)
            self.assertEqual(m['noise_excluded_from_map'],1);self.assertEqual(m['non_noise_matched'],2);self.assertEqual(m['non_noise_outside_stl_xy'],1)
            self.assertEqual(m['above_0_1m'],1);self.assertEqual(m['max_m'],1)
            self.assertTrue((root/'result'/'difference-map.png').is_file())

if __name__=='__main__':unittest.main()
