import unittest
import numpy as np
from shapely.geometry import box
from lidar_roof_surface import wall_mesh,clean_field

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
