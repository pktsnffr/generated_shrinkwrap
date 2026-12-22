import unittest
import numpy as np
from shapely.geometry import box
from lidar_roof_surface import (wall_mesh,clean_field,PointIndex,
                                simplify_components,validate_settings,
                                WALL_SUPPORT_RING_M,WALL_SEARCH_DISTANCE_M,
                                WALL_EVIDENCE_CELL_M)

class RoofWallTests(unittest.TestCase):
    def cloud(self,roof=True):
        x,y=np.meshgrid(np.arange(41.),np.arange(41.))
        outside=~((x>10)&(x<25)&(y>10)&(y<25))
        ground=np.c_[x[outside],y[outside],np.zeros(outside.sum())]
        r=np.c_[x[~outside],y[~outside],10+.2*x[~outside]]
        p=np.r_[ground,r] if roof else ground
        g=np.r_[np.ones(len(ground)),np.zeros(len(r))] if roof else np.ones(len(ground))
        return p,g
    def test_variable_roof_and_vertical_walls(self):
        p,g=self.cloud();v,f,perimeter,grid,stats=wall_mesh(p,g,[{'id':'ms','source':'microsoft','geometry':box(10,10,25,25)}],32,.8,1)
        self.assertEqual(stats['supported_buildings'],1)
        roof=v[v[:,2]>8]
        self.assertGreater(np.ptp(roof[:,2]),1)
        facets=v[f]; normals=np.cross(facets[:,1]-facets[:,0],facets[:,2]-facets[:,0])
        self.assertTrue(np.any((np.abs(normals[:,2])<1e-8)&(np.ptp(facets[:,:,2],axis=1)>5)))
        self.assertTrue(np.isfinite(v).all())
    def test_footprint_without_roof_evidence_is_not_extruded(self):
        p,g=self.cloud(False)
        *_,stats=wall_mesh(p,g,[{'id':'ms','source':'microsoft','geometry':box(10,10,25,25)}],32,.8,1)
        self.assertEqual(stats['supported_buildings'],0)
    def test_isolated_spike_is_removed(self):
        z=np.zeros((20,20));z[10,10]=100
        clean,count=clean_field(z,1)
        self.assertEqual(count,1);self.assertLess(clean.max(),1)

    def test_dense_ground_under_roof_does_not_satisfy_shadow_proxy(self):
        p,g=self.cloud()
        x,y=np.meshgrid(np.arange(11.,25.),np.arange(11.,25.))
        extra=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        p=np.r_[p,extra];g=np.r_[g,np.ones(len(extra))]
        *_,stats=wall_mesh(p,g,[{'id':'ms','source':'microsoft','geometry':box(10,10,25,25)}],32,.8,1)
        self.assertEqual(stats['supported_buildings'],0)

    def test_index_matches_full_scan_including_projected_boundaries(self):
        xy=np.array([[-13156461.49,3997086.76],[-13156460.,3997087.],
                     [-13156458.,3997090.],[-13156460.,3997090.],[-13156462.,3997087.]])
        index=PointIndex(xy)
        for bounds in [(-13156461.49,3997086.76,-13156460.,3997090.),
                       (-13156460.,3997087.,-13156460.,3997087.),
                       (-1.,0.,1.,2.)]:
            x1,y1,x2,y2=bounds
            expected=np.flatnonzero((xy[:,0]>=x1)&(xy[:,0]<=x2)&(xy[:,1]>=y1)&(xy[:,1]<=y2))
            np.testing.assert_array_equal(index.within_bounds(bounds),expected)

    def test_known_infrastructure_is_not_replaced_by_a_primitive(self):
        top=np.zeros((128,128));top[40:50,40:50]=10
        ground=np.zeros_like(top);axis=np.arange(128.)
        _,count=simplify_components(top.copy(),ground,axis,axis,np.zeros_like(top,dtype=bool))
        self.assertEqual(count,1)
        protected=np.zeros_like(top,dtype=bool);protected[45,45]=True
        result,count=simplify_components(top.copy(),ground,axis,axis,protected)
        self.assertEqual(count,0);np.testing.assert_array_equal(result,top)

    def test_invalid_controls_are_rejected(self):
        for args in [(80,float('nan'),2),(80,.85,1.5),(80.5,.85,2),(300,.85,2)]:
            with self.subTest(args=args),self.assertRaises(ValueError):validate_settings(*args)

    def test_unattached_vegetation_outside_wall_is_not_flattened_to_ground(self):
        p,g=self.cloud()
        x,y=np.meshgrid(np.arange(26,28.1,.2),np.arange(15,21.1,.2))
        extra=np.c_[x.ravel(),y.ravel(),np.full(x.size,7.)]
        p=np.r_[p,extra];g=np.r_[g,np.full(len(extra),4)]
        v,_,_,_,stats=wall_mesh(p,g,[{'id':'ms','source':'microsoft','geometry':box(10,10,25,25)}],16,.85,1)
        near=(v[:,0]>26)&(v[:,0]<27.5)&(v[:,1]>15)&(v[:,1]<21)
        self.assertTrue(near.any());self.assertGreater(v[near,2].max(),1)
        self.assertEqual(stats['merged_collar_vertices'],0)

    def test_wall_evidence_distances_do_not_change_with_grid_resolution(self):
        p,g=self.cloud();footprint={'id':'ms','source':'microsoft','geometry':box(10,10,25,25)}
        for resolution in (24,40):
            with self.subTest(resolution=resolution):
                *_,stats=wall_mesh(p,g,[footprint],resolution,.85,1)
                self.assertEqual(stats['wall_support_ring_m'],WALL_SUPPORT_RING_M)
                self.assertEqual(stats['wall_search_distance_m'],WALL_SEARCH_DISTANCE_M)
                self.assertEqual(stats['wall_evidence_cell_m'],WALL_EVIDENCE_CELL_M)
