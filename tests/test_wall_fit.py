import unittest
import numpy as np
from shapely.geometry import box,Point
from lidar_wall_fit import fit_outline
from lidar_roof_surface import PointIndex

class WallFitTests(unittest.TestCase):
    def fixture(self, exterior_group=0, floor=False):
        x,y=np.meshgrid(np.arange(0,12.1,.25),np.arange(0,10.1,.25))
        p=np.c_[x.ravel(),y.ravel(),np.full(x.size,10.)]
        g=np.where(p[:,0]>10,exterior_group,0)
        samples=p[p[:,0]<10][::8]
        if floor:
            q=p[p[:,0]>10].copy();q[:,2]=0
            p=np.r_[p,q];g=np.r_[g,np.ones(len(q))]
        return p,g,samples
    def fit(self,p,g,samples,neighbors=()):
        return fit_outline(box(0,0,10,10),samples,p,g,PointIndex(p[:,:2]),lambda xy:np.zeros(len(xy)),list(neighbors),max_shift=5)
    def test_connected_roof_height_returns_move_wall(self):
        p,g,s=self.fixture();geom,stats=self.fit(p,g,s)
        self.assertTrue(geom.contains(Point(11.5,5)))
        self.assertLessEqual(geom.bounds[2],15)
        self.assertGreater(stats['attached_returns'],0)
    def test_known_vegetation_cannot_move_wall(self):
        p,g,s=self.fixture(4);geom,stats=self.fit(p,g,s)
        self.assertTrue(geom.equals(box(0,0,10,10)));self.assertEqual(stats['attached_returns'],0)
    def test_measured_floor_blocks_ambiguous_attachment(self):
        p,g,s=self.fixture(floor=True);geom,stats=self.fit(p,g,s)
        self.assertTrue(geom.equals(box(0,0,10,10)))
    def test_neighboring_footprint_is_not_consumed(self):
        p,g,s=self.fixture();neighbor=box(12,.1,15,9.9);geom,_=self.fit(p,g,s,[neighbor])
        self.assertFalse(geom.intersects(neighbor));self.assertTrue(geom.covers(box(0,0,10,10)))

    def test_supported_upper_cluster_can_recover_an_undersized_eave(self):
        p,g,_=self.fixture();p[:,2]=20
        # Local prior-edge samples are lower than the upper roof cluster.
        x,y=np.meshgrid(np.arange(8.,10.,.25),np.arange(0.,10.,.25))
        low=np.c_[x.ravel(),y.ravel(),np.full(x.size,7.)]
        x,y=np.meshgrid(np.arange(0.,4.,.25),np.arange(0.,10.,.25))
        high=np.c_[x.ravel(),y.ravel(),np.full(x.size,20.)]
        geom,stats=self.fit(p,g,np.r_[low,high])
        self.assertTrue(geom.contains(Point(11.5,5)));self.assertGreater(stats['attached_returns'],0)
