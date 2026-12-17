import json,struct,tempfile,unittest
from pathlib import Path
import numpy as np
from lidar_surface import write_stl_facets
from lidar_validation import TriangleDistance

class SurfaceDistanceTests(unittest.TestCase):
    def test_vertical_face_distance_is_not_vertical_top_difference(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);origin=np.array([1e7,3.9e6,20.])
            triangles=np.array([[[0,0,0],[0,1,100],[0,-1,100]],
                                [[-10,-10,0],[10,-10,0],[0,10,0]]],dtype=float)
            stl=root/'surface.stl';meta=root/'surface_metadata.json'
            with stl.open('wb') as f:f.write(b' '.ljust(80,b' '));f.write(struct.pack('<I',len(triangles)));write_stl_facets(f,triangles)
            meta.write_text(json.dumps({'mesh_origin':origin.tolist()}))
            points=origin+[[.06,0,50],[2,0,50],[.06,0,110],[1,0,.5]]
            result=TriangleDistance(stl,meta).query(points)
            np.testing.assert_allclose(result,[.06,2,np.sqrt(100+.06**2),.5],atol=1e-7)

    def test_regional_baseline_rejects_reordered_points(self):
        from lidar_validation import regional_report
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
            np.savez(root/'points.npz',points=points,classification_group=[1,1,1])
            np.savez(root/'other.npz',points=points[::-1],classification_group=[1,1,1])
            np.savez(root/'after.npz',signed_difference=[0.,0.,0.])
            np.savez(root/'before.npz',signed_difference=[0.,0.,0.])
            (root/'difference-metadata.json').write_text(json.dumps({'points_file':str(root/'other.npz')}))
            with self.assertRaisesRegex(ValueError,'ordering'):
                regional_report(root/'points.npz',root/'surface.json',root/'after.npz',root/'regions.json',root/'before.npz',distance_samples=0)
