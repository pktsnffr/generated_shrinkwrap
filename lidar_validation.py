"""Regional geometry checks that distinguish roofs, wall transitions and other features."""
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.strtree import STRtree
from lidar_building_mesh import load_footprints,lidar_bounds


def regional_report(points_path,surface_metadata,difference_path,output_path,baseline_difference=None,*,distance_samples=128):
    points_path=Path(points_path)
    with np.load(points_path) as a:p=a['points'];g=a['classification_group']
    with np.load(difference_path) as a:after=a['signed_difference']
    before=None
    if baseline_difference is not None:
        with np.load(baseline_difference) as a:before=a['signed_difference']
        if before.shape!=after.shape:raise ValueError('Baseline must use the same points in the same order')
        provenance=Path(baseline_difference).with_name('difference-metadata.json')
        if not provenance.is_file():raise ValueError('Baseline point provenance is required')
        baseline_points=json.loads(provenance.read_text())['points_file']
        with np.load(baseline_points) as archive:
            if not np.array_equal(archive['points'],p) or not np.array_equal(archive['classification_group'],g):
                raise ValueError('Baseline point data or ordering differs from current input')
    meta=json.loads(Path(surface_metadata).read_text());source=json.loads((points_path.parent/'metadata.json').read_text());lo,hi=lidar_bounds(p,g)
    loaded=load_footprints(points_path.parent,source.get('crs_wkt') or source['crs'],(*lo,*hi))
    # Validation regions must not depend on which buildings a candidate run
    # accepted.  Use every disjoint source footprint so settings are compared
    # against identical point cohorts.
    geoms=[f['geometry'] for f in (loaded[0] if loaded else [])]
    cores=[core for geom in geoms if not (core:=geom.buffer(-4)).is_empty]
    tree=STRtree(geoms);coretree=STRtree(cores)
    inside=np.zeros(len(p),bool);core=inside.copy();near=inside.copy()
    for start in range(0,len(p),200000):
        q=shapely.points(p[start:start+200000,0],p[start:start+200000,1])
        for target,index,predicate in [(inside,tree,'within'),(core,coretree,'within'),(near,tree,'dwithin')]:
            hit=index.query(q,predicate=predicate,**({'distance':4} if predicate=='dwithin' else {}))
            if hit.size:target[start+np.unique(hit[0])]=True
    valid=g!=6
    bins=np.floor((p[:,:2]-lo)/2).astype(int);size=bins.max(axis=0)+1;cell=bins[:,1]*size[0]+bins[:,0]
    top=np.full(int(np.prod(size)),-np.inf);np.maximum.at(top,cell[valid],p[valid,2]);upper=valid&(p[:,2]>=top[cell]-.15)
    zones={'all_nonnoise':valid,'classified_ground':valid&(g==1),'roof_core_upper_returns':upper&core,
           'source_footprint_exterior_4m_unclassified':valid&near&~inside&(g==0),'other_unclassified':valid&~near&(g==0)}
    def stats(delta,mask):
        d=delta[mask&np.isfinite(delta)]
        return {'count':int(len(d)),'outside_stl_xy':int(np.count_nonzero(mask&~np.isfinite(delta))),
                'above_1m':int(np.count_nonzero(d>1)),'above_5m':int(np.count_nonzero(d>5)),
                'below_1m':int(np.count_nonzero(d< -1)),'median_signed_m':float(np.median(d)) if len(d) else None,
                'max_signed_m':float(d.max()) if len(d) else None}
    result={'definition':'Point Z minus STL top Z at same XY. Regions use fixed original source footprints; upper returns are within 0.15 m of the maximum in each 2 m XY cell. Horizontal distances are source projected metres, not geodesic distances.',
            'baseline_requirement':'Same input point archive and order; never compare unrelated scans by array index.',
            'regions':{name:{'after':stats(after,mask),**({'before':stats(before,mask)} if before is not None else {})} for name,mask in zones.items()}}
    if not isinstance(distance_samples,int) or not 0<=distance_samples<=1024:raise ValueError('distance sample count must be 0–1024')
    if distance_samples:
        after_tree=TriangleDistance(Path(surface_metadata).with_name('surface.stl'),surface_metadata)
        before_tree=None
        if before is not None:
            reference=json.loads(provenance.read_text())
            before_tree=TriangleDistance(reference['stl_file'],reference['surface_metadata'])
        cohorts={'scene_uniform_sample':valid,'source_exterior_wall_band':zones['source_footprint_exterior_4m_unclassified'],
                 'roof_core_upper_returns':zones['roof_core_upper_returns'],
                 ('previous_above_1m' if before is not None else 'current_above_1m'):valid&((before if before is not None else after)>1)}
        cohorts['classified_ground']=zones['classified_ground']
        rng=np.random.default_rng(42);distances={}
        def summary(d):return {'samples':len(d),'median_m':float(np.median(d)),'p95_m':float(np.quantile(d,.95)),'above_1m':int((d>1).sum())}
        for name,mask in cohorts.items():
            ids=np.flatnonzero(mask)
            if not len(ids):continue
            ids=rng.choice(ids,size=min(distance_samples,len(ids)),replace=False)
            distances[name]={'after':summary(after_tree.query(p[ids]))}
            if before_tree is not None:distances[name]['before']=summary(before_tree.query(p[ids]))
        result['nearest_triangle_3d']={'definition':'Nearest-triangle Euclidean distances in mesh coordinates (projected XY, assumed metre Z), for deterministic sampled cohorts only; not whole-scene rates or signed top-envelope differences.','cohorts':distances}
    Path(output_path).write_text(json.dumps(result,indent=2)+'\n');return result


class TriangleDistance:
    """Exact nearest-triangle distances with conservative spatial pruning.

    A nearest vertex gives an upper bound. Every potentially closer triangle
    must intersect that bound's XY square and 3D bounding box, including tall
    vertical faces whose centroids would be poor nearest-neighbor candidates.
    """
    def __init__(self,stl_path,metadata_path):
        from scipy.spatial import cKDTree
        from lidar_surface import STL_TRIANGLE
        path=Path(stl_path);count=(path.stat().st_size-84)//50
        with path.open('rb') as stream:header=stream.read(84)
        if count<=0 or path.stat().st_size!=84+count*50 or len(header)!=84 or int.from_bytes(header[80:84],'little')!=count:raise ValueError('Invalid STL length')
        records=np.memmap(path,dtype=STL_TRIANGLE,mode='r',offset=84,shape=(count,))
        self.origin=np.asarray(json.loads(Path(metadata_path).read_text())['mesh_origin'])
        self.triangles=np.asarray(records['vertices'],dtype=float)
        normal=np.cross(self.triangles[:,1]-self.triangles[:,0],self.triangles[:,2]-self.triangles[:,0])
        if self.origin.shape!=(3,) or not np.isfinite(self.origin).all() or not np.isfinite(self.triangles).all() or np.any(np.linalg.norm(normal,axis=1)==0):raise ValueError('Invalid STL geometry or origin')
        self.low=self.triangles.min(axis=1);self.high=self.triangles.max(axis=1)
        self.vertices=cKDTree(self.triangles.reshape(-1,3))
        self.index=STRtree(shapely.polygons(self.triangles[:,:,:2]))

    def query(self,points):
        points=np.asarray(points,dtype=float)-self.origin;upper=self.vertices.query(points)[0];result=[]
        for p,radius in zip(points,upper):
            r=float(radius)+1e-6
            ids=self.index.query(shapely.box(p[0]-r,p[1]-r,p[0]+r,p[1]+r))
            delta=np.maximum(np.maximum(self.low[ids]-p,p-self.high[ids]),0)
            ids=ids[np.einsum('ij,ij->i',delta,delta)<=r*r]
            if not len(ids):raise ValueError('No triangle inside the nearest-vertex bound')
            a,b,c=np.moveaxis(self.triangles[ids],1,0);n=np.cross(b-a,c-a);n2=np.einsum('ij,ij->i',n,n)
            dot=np.einsum('ij,ij->i',p-a,n)
            projected=p-n*(dot/n2)[:,None]
            inside=np.ones(len(ids),bool)
            for u,v in ((a,b),(b,c),(c,a)):
                inside &= np.einsum('ij,ij->i',np.cross(v-u,projected-u),n)>=-1e-12*n2
            squared=np.where(inside,dot*dot/n2,np.inf)
            for u,v in ((a,b),(b,c),(c,a)):
                edge=v-u;length=np.einsum('ij,ij->i',edge,edge)
                t=np.clip(np.einsum('ij,ij->i',p-u,edge)/length,0,1)
                d=p-(u+t[:,None]*edge)
                squared=np.minimum(squared,np.einsum('ij,ij->i',d,d))
            result.append(float(np.sqrt(squared.min())))
        return np.asarray(result)
