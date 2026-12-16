import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, box
from lidar_building_mesh import _stabilize_footprint_boundaries
from lidar_surface import generate_surface
from lidar_volume import generate_volume


class FootprintSurfaceTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        x,y=np.meshgrid(np.arange(500000,500041),np.arange(3700000,3700041))
        ground=np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
        a=(x>500005)&(x<500012)&(y>3700005)&(y<3700012)
        b=(x>500020)&(x<500027)&(y>3700020)&(y<3700027)
        roofs=np.r_[np.column_stack((x[a],y[a],np.full(a.sum(),10.))),np.column_stack((x[b],y[b],np.full(b.sum(),7.)))]
        groups=np.r_[np.ones(len(ground),dtype=np.uint8),np.full(len(roofs),5,dtype=np.uint8)]
        np.savez(self.root/'points.npz',points=np.r_[ground,roofs],classification_group=groups)
        (self.root/'metadata.json').write_text(json.dumps({'crs':'EPSG:32611'}))
        tr=Transformer.from_crs(32611,4326,always_xy=True)
        def feature(id,x1,y1,x2,y2,osm=False):
            ring=[tr.transform(a,b) for a,b in [(x1,y1),(x2,y1),(x2,y2),(x1,y2),(x1,y1)]]
            return {'type':'Feature','id':id,'properties':{'tags':{'building':'yes'}} if osm else {},'geometry':{'type':'Polygon','coordinates':[ring]}}
        self.ms=[feature('ms/first',500005,3700005,500012,3700012),feature('ms/ground_only',500030,3700005,500036,3700011)]
        self.osm=[feature('way/overlap',500005,3700005,500012,3700012,True),feature('way/fallback',500020,3700020,500027,3700027,True)]
        for name,features in (('microsoft_buildings.geojson',self.ms),('osm_features.geojson',self.osm)):
            (self.root/name).write_text(json.dumps({'type':'FeatureCollection','features':features}))

    def test_vertical_walls_lidar_heights_priority_and_watertight_volume(self):
        metadata=generate_surface(self.root/'points.npz',self.root/'surface',resolution=32)
        stats=metadata['footprint_guidance']
        self.assertEqual(stats['supported_buildings'],2)
        self.assertEqual(stats['insufficient_lidar'],1)
        self.assertEqual({f['source'] for f in stats['buildings']},{'microsoft','osm'})
        self.assertEqual(sorted(f['roof_z_m'] for f in stats['buildings']),[7.,10.])
        self.assertGreater(stats['surface_geometry']['building_roof_triangles'],0)
        self.assertGreater(stats['surface_geometry']['building_wall_triangles'],0)
        self.assertGreater(stats['surface_geometry']['terrain_and_other_feature_triangles'],0)
        with np.load(self.root/'surface'/'surface.npz') as a:
            v,f=a['vertices'],a['faces'];face=v[f]
            dx=np.ptp(face[:,:,0],axis=1)
            dy=np.ptp(face[:,:,1],axis=1);dz=np.ptp(face[:,:,2],axis=1)
            self.assertGreater(np.count_nonzero(((dx<1e-4)|(dy<1e-4))&(dz>5)),0)
        vol=generate_volume(self.root/'surface'/'surface.npz',self.root/'volume',clearance=10)
        self.assertTrue(vol['watertight_edges'])
        # 40×40 ground, 10 m max roof and 10 m clearance; building footprints 7×7.
        self.assertAlmostEqual(vol['volume_m3'],40.02*40.02*20-49*10-49*7,delta=.05)

    def test_clustered_returns_do_not_extrude_full_footprint(self):
        with np.load(self.root/'points.npz') as a:
            ground=a['points'][a['classification_group']==1]
        cluster=np.array([[500006,3700006,10],[500006.1,3700006,10],
                          [500006,3700006.1,10],[500006.1,3700006.1,10]])
        np.savez(self.root/'points.npz',points=np.r_[ground,cluster],
                 classification_group=np.r_[np.ones(len(ground),dtype=np.uint8),np.full(4,5,dtype=np.uint8)])
        meta=generate_surface(self.root/'points.npz',self.root/'cluster',resolution=32)
        self.assertEqual(meta['footprint_guidance']['supported_buildings'],0)
        self.assertGreaterEqual(meta['footprint_guidance']['insufficient_spatial_support'],1)

    def test_ground_support_is_not_below_classified_ground_returns(self):
        from shapely.strtree import STRtree
        import shapely
        with np.load(self.root/'points.npz') as a:
            points=a['points']; groups=a['classification_group']
        extra=np.array([[500015.3,3700014.2,4.0]])
        points=np.r_[points,extra];groups=np.r_[groups,np.array([1],dtype=np.uint8)]
        np.savez(self.root/'points.npz',points=points,classification_group=groups)
        meta=generate_surface(self.root/'points.npz',self.root/'ground_contact',resolution=16)
        with np.load(self.root/'ground_contact'/'surface.npz') as a:
            v=a['vertices'];face=v[a['faces']]
        xy=face[:,:,:2]
        cross=(xy[:,1,0]-xy[:,0,0])*(xy[:,2,1]-xy[:,0,1])-(xy[:,1,1]-xy[:,0,1])*(xy[:,2,0]-xy[:,0,0])
        face=face[cross>1e-10];tree=STRtree(shapely.polygons(face[:,:,:2]))
        g=points[groups==1];q=tree.query(shapely.points(g[:,0],g[:,1]),predicate='intersects');pi,ti=q
        self.assertEqual(len(np.unique(pi)),len(g))
        v=face[ti];p=g[pi,:2]
        det=(v[:,1,1]-v[:,2,1])*(v[:,0,0]-v[:,2,0])+(v[:,2,0]-v[:,1,0])*(v[:,0,1]-v[:,2,1])
        a=((v[:,1,1]-v[:,2,1])*(p[:,0]-v[:,2,0])+(v[:,2,0]-v[:,1,0])*(p[:,1]-v[:,2,1]))/det
        b=((v[:,2,1]-v[:,0,1])*(p[:,0]-v[:,2,0])+(v[:,0,0]-v[:,2,0])*(p[:,1]-v[:,2,1]))/det
        z=a*v[:,0,2]+b*v[:,1,2]+(1-a-b)*v[:,2,2]
        self.assertGreaterEqual(float((z-g[pi,2]).min()),-1e-7)

    def test_unmapped_non_noise_features_are_not_discarded(self):
        from lidar_difference import read_surface, compare_points
        with np.load(self.root/'points.npz') as a:
            points=a['points'];groups=a['classification_group']
        # An unmapped elevated feature, including a point outside ground bounds.
        extra=np.array([[500015,3700014,6.0],[500016,3700014,7.0],
                        [500015,3700015,5.0],[500042,3700030,4.0]])
        points=np.r_[points,extra];groups=np.r_[groups,np.array([0,4,0,0],dtype=np.uint8)]
        np.savez(self.root/'points.npz',points=points,classification_group=groups)
        meta=generate_surface(self.root/'points.npz',self.root/'retained',resolution=32)
        self.assertGreater(meta['footprint_guidance']['nonnoise_returns_outside_buildings'],0)
        triangles=read_surface(self.root/'retained'/'surface.stl',self.root/'retained'/'surface_metadata.json')
        differences=compare_points(points,triangles)
        self.assertTrue(np.isfinite(differences).all())
        self.assertLessEqual(float(np.max(differences)),0.01)

    def test_stl_rounding_boundary_chooses_an_offset_clear_of_returns(self):
        # A single fixed offset can move the wall onto a different return.
        step=float(np.spacing(np.float32(1000.0)))
        first=step+2e-6
        third=3*step+2e-6
        points=np.array([[10-first,15,10],[10-third,15,100]])
        groups=np.array([0,6],dtype=np.uint8)  # The second return is noise.
        stats={}
        result=_stabilize_footprint_boundaries(
            [{'id':'building','geometry':box(10,10,20,20)}],points,groups,
            (0,0,1000,1000),stats)
        adjustment=stats['stl_boundary_adjustment']
        self.assertEqual(adjustment['near_boundary_return_count'],0)
        self.assertGreaterEqual(adjustment['maximum_offset_m'],third)
        self.assertLessEqual(adjustment['maximum_offset_m'],.001)
        self.assertGreater(result[0]['geometry'].boundary.distance(Point(*points[0,:2])),
                           adjustment['guard_distance_m'])

    def test_exported_stl_covers_returns_next_to_a_building_wall(self):
        from lidar_difference import read_surface, compare_points
        with np.load(self.root/'points.npz') as archive:
            points=archive['points']; groups=archive['classification_group']
        # Returns straddle a footprint wall at distances comparable to a local
        # float32 STL quantum, with heights supported by the building's roof.
        extra=np.array([[500005-0.000006,3700008.25,9.5],
                        [500005+0.000003,3700008.75,9.5],
                        [500005-0.000020,3700009.25,9.5]])
        points=np.r_[points,extra];groups=np.r_[groups,np.zeros(len(extra),dtype=np.uint8)]
        np.savez(self.root/'points.npz',points=points,classification_group=groups)
        meta=generate_surface(self.root/'points.npz',self.root/'boundary',resolution=32)
        triangles=read_surface(self.root/'boundary'/'surface.stl',
                               self.root/'boundary'/'surface_metadata.json')
        residuals=compare_points(points,triangles)
        self.assertTrue(np.isfinite(residuals).all())
        self.assertLessEqual(float(np.max(residuals)),0.01)
        self.assertEqual(meta['footprint_guidance']['stl_boundary_adjustment']['near_boundary_return_count'],0)
        volume=generate_volume(self.root/'boundary'/'surface.npz',self.root/'boundary-volume',clearance=10)
        self.assertTrue(volume['watertight_edges'])

    def test_ground_only_does_not_create_buildings(self):
        with np.load(self.root/'points.npz') as a:
            p=a['points'];g=a['classification_group']
        p=p[g==1];g=g[g==1]
        np.savez(self.root/'points.npz',points=p,classification_group=g)
        meta=generate_surface(self.root/'points.npz',self.root/'ground',resolution=32)
        self.assertEqual(meta['footprint_guidance']['supported_buildings'],0)
        with np.load(self.root/'ground'/'surface.npz') as a:self.assertEqual(float(a['vertices'][:,2].max()),0)

if __name__=='__main__':unittest.main()
