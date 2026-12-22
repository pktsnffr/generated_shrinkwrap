import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from shapely.geometry import box

from lidar_bridge import BridgeOptions, reconstruct, slab, tube, apply_components, combine_surface
from lidar_roof_surface import wall_mesh
from lidar_mesh_volume import validate_facets,conform_stl_facets


class BridgeComponentTests(unittest.TestCase):
    def cloud(self):
        x,y=np.meshgrid(np.arange(0.,101.,2.),np.arange(0.,61.,2.))
        ground=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        x,y=np.meshgrid(np.arange(10.,91.),np.arange(26.,35.))
        deck=np.c_[x.ravel(),y.ravel(),10.+x.ravel()*.01]
        return np.r_[ground,deck],np.r_[np.ones(len(ground),int),np.full(len(deck),3)]

    def test_no_classified_bridge_is_a_noop(self):
        p,g=self.cloud();g[g==3]=0
        self.assertIsNone(reconstruct(p,g,[],BridgeOptions()))
        self.assertIsNone(reconstruct(p,g,[],BridgeOptions(enabled=False)))

    def test_deck_and_terrain_remain_separate_with_horizontal_clearance(self):
        p,g=self.cloud();v,f,edge,grid,stats=wall_mesh(p,g,[],32,.85,1)
        model=reconstruct(p,g,[],BridgeOptions())
        self.assertIsNotNone(model)
        v,report=apply_components(v,f,edge,grid,p,g,[],model)
        v,f,solid,_=combine_surface(v,f,edge,model)
        o=model['origin']
        # A vertical ray sees terrain, underside and top. A cross-channel ray
        # halfway up to the deck must pass through unblocked air.
        hits=solid.ray_cast(np.array([50.,30.,20.])-o,np.array([50.,30.,-1.])-o)
        self.assertGreaterEqual(len(hits),3)
        self.assertEqual(len(solid.ray_cast(np.array([50.,15.,5.])-o,np.array([50.,45.,5.])-o)),0)
        mesh=solid.to_mesh64();validate_facets(np.asarray(mesh.vert_properties)[np.asarray(mesh.tri_verts)].astype(np.float32))
        from lidar_volume import generate_volume
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);x,y,z=grid
            np.savez(root/'surface.npz',vertices=v,faces=f,perimeter=np.empty(0,int),x=x,y=y,z=z,
                     solid_vertices=np.asarray(mesh.vert_properties)+o,solid_faces=np.asarray(mesh.tri_verts),
                     solid_floor=solid.bounding_box()[2]+o[2])
            volume=generate_volume(root/'surface.npz',root/'volume',clearance=10)
            self.assertTrue(volume['watertight_edges'])

    def test_building_vertices_are_unchanged_in_bridge_corridor(self):
        p,g=self.cloud();v,f,edge,grid,stats=wall_mesh(p,g,[],32,.85,1)
        model=reconstruct(p,g,[],BridgeOptions())
        geom=box(40,20,60,40)
        buildings=[{'fitted_outline_xy':json.loads(__import__('shapely').to_geojson(geom))}]
        adjusted,_=apply_components(v,f,edge,grid,p,g,buildings,model)
        protected=(v[:,0]>=38)&(v[:,0]<=62)&(v[:,1]>=18)&(v[:,1]<=42)
        np.testing.assert_array_equal(adjusted[protected],v[protected])

    def test_independent_cables_do_not_generate_a_membrane(self):
        a=tube(np.array([0.,0.,0.]),np.array([10.,0.,10.]),.2)
        b=tube(np.array([0.,4.,0.]),np.array([10.,4.,10.]),.2)
        union=a+b
        self.assertEqual(len(union.decompose()),2)
        self.assertEqual(len(union.ray_cast([5.,2.,-1.],[5.,2.,12.])),0)
        mesh=union.to_mesh64();validate_facets(np.asarray(mesh.vert_properties)[np.asarray(mesh.tri_verts)].astype(np.float32))

    def test_overlapping_xy_decks_keep_distinct_vertical_layers(self):
        p,g=self.cloud();upper=p[g==3].copy();upper[:,2]+=20
        p=np.r_[p,upper];g=np.r_[g,np.full(len(upper),3)]
        model=reconstruct(p,g,[],BridgeOptions())
        self.assertEqual(len(model['records']),2)
        self.assertEqual(sum(r['deck_returns'] for r in model['records']),len(upper)*2)

    def test_strong_nonbridge_classes_are_preserved_inside_bridge_region(self):
        p,g=self.cloud();extra=np.tile([50.,30.,11.],(5,1));classes=np.array([1,2,4,5,7])
        p=np.r_[p,extra];g=np.r_[g,classes];before=p.copy();before_groups=g.copy()
        model=reconstruct(p,g,[],BridgeOptions())
        self.assertFalse(model['excluded'][-5:].any())
        np.testing.assert_array_equal(p,before);np.testing.assert_array_equal(g,before_groups)

    def test_nonfinite_and_nonphysical_controls_fail(self):
        for opts in [BridgeOptions(deck_thickness=float('nan')),BridgeOptions(deck_thickness=-1),BridgeOptions(cable_radius=0)]:
            with self.assertRaises(ValueError):opts.validate()

    def test_export_subdivides_a_collinear_t_junction_without_moving_vertices(self):
        v=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[0.,0.,2.],[1.,0.,0.]])
        f=np.array([[0,2,4],[4,2,1],[0,1,3],[1,2,3],[2,0,3]])
        result=conform_stl_facets(v[f]);validate_facets(result)
        self.assertEqual(len(result),6)
        self.assertTrue(set(map(tuple,result.reshape(-1,3))).issubset(set(map(tuple,v))))


if __name__=='__main__':unittest.main()
