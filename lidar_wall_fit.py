"""Fit footprint priors to coherent LiDAR edges without deleting a wall collar."""
import numpy as np
import shapely
from scipy.ndimage import binary_propagation
from scipy.spatial import cKDTree


def roof_samples(roof, origin, spacing):
    """Retain upper XY samples and reject isolated high/low neighborhoods."""
    bins=np.floor((roof[:,:2]-origin)/spacing).astype(int)
    _,inverse=np.unique(bins,axis=0,return_inverse=True)
    heights=np.full(inverse.max()+1,-np.inf);np.maximum.at(heights,inverse,roof[:,2])
    winners=np.full(len(heights),len(roof));ids=np.flatnonzero(roof[:,2]==heights[inverse]);np.minimum.at(winners,inverse[ids],ids)
    samples=roof[winners]
    if len(samples)>=8:
        _,neighbors=cKDTree(samples[:,:2]).query(samples[:,:2],k=8)
        median=np.median(samples[neighbors,2],axis=1)
        keep=(samples[:,2]<=median+5)&(samples[:,2]>=median-3)
        if keep.sum()>=4:samples=samples[keep]
    return samples


def fit_outline(geom, samples, points, groups, index, ground, neighbors, *, max_shift=5., spacing=1.):
    """Attach connected roof-height cells; leave unsupported exterior data alone.

    This is a bounded footprint-prior adjustment, not facade reconstruction.
    Known vegetation/ground cannot vote for an expansion. Sparse/isolated returns
    and cells dominated by measured ground are not sufficient attachment evidence.
    """
    envelope=geom.buffer(max_shift)
    ids=index.within_bounds(envelope.bounds)
    q=points[ids];g=groups[ids]
    near=shapely.contains_xy(envelope,q[:,0],q[:,1]);inside=shapely.intersects_xy(geom,q[:,0],q[:,1])
    _,nn=cKDTree(samples[:,:2]).query(q[:,:2],k=min(8,len(samples)))
    if nn.ndim==1:nn=nn[:,None]
    expected=np.quantile(samples[nn,2],.75,axis=1)
    gz=ground(q[:,[1,0]])
    tolerance=np.maximum(3.,(expected-gz)*.15)
    high_reference=float(np.quantile(samples[:,2],.9))
    high_tolerance=np.maximum(3.,(high_reference-gz)*.15)
    # An undersized prior may contain low facade samples at an eave while the
    # true upper roof is just outside. Also test the supported upper roof cluster.
    height_match=(np.abs(q[:,2]-expected)<=tolerance)|(np.abs(q[:,2]-high_reference)<=high_tolerance)
    compatible=near&~inside&np.isin(g,(0,5))&(q[:,2]>gz+2)&height_match
    stats={'candidate_returns':int(compatible.sum()),'attached_returns':0,'original_area':float(geom.area),'fitted_area':float(geom.area),'max_shift':max_shift}
    if not compatible.any():return geom,stats
    lo=np.array(envelope.bounds[:2]);hi=np.array(envelope.bounds[2:]);size=np.ceil((hi-lo)/spacing).astype(int)+1
    bins=np.clip(np.floor((q[:,:2]-lo)/spacing).astype(int),0,size-1)
    shape=(size[1],size[0]);votes=np.zeros(shape,dtype=int);floor=np.zeros(shape,dtype=int)
    np.add.at(votes,(bins[compatible,1],bins[compatible,0]),1)
    floor_ids=near&(g==1);np.add.at(floor,(bins[floor_ids,1],bins[floor_ids,0]),1)
    yy,xx=np.meshgrid(lo[1]+(np.arange(size[1])+.5)*spacing,lo[0]+(np.arange(size[0])+.5)*spacing,indexing='ij')
    seed=shapely.contains_xy(geom,xx,yy)
    evidence=(votes>=2)&(floor<=votes*.5)
    connected=binary_propagation(seed,structure=np.ones((3,3)),mask=seed|evidence)
    attached=compatible&connected[bins[:,1],bins[:,0]]&evidence[bins[:,1],bins[:,0]]
    if np.unique(bins[attached],axis=0).shape[0]<3:return geom,stats
    xy=np.unique(bins[attached],axis=0)*spacing+lo
    additions=shapely.union_all(shapely.box(xy[:,0],xy[:,1],xy[:,0]+spacing,xy[:,1]+spacing)).buffer(.75*spacing,join_style='mitre')
    candidate=shapely.union_all([geom,additions]).intersection(envelope).simplify(.3*spacing,preserve_topology=True)
    # Keep the source footprint and a gap from neighboring building outlines.
    extra=candidate.difference(geom)
    if neighbors:extra=extra.difference(shapely.union_all(neighbors).buffer(.05))
    candidate=shapely.union_all([geom,extra])
    if candidate.geom_type=='MultiPolygon':
        candidate=max((part for part in candidate.geoms if part.intersects(geom)),key=lambda part:part.area,default=geom)
    if candidate.geom_type!='Polygon' or not candidate.is_valid:return geom,stats
    stats['attached_returns']=int((attached&shapely.intersects_xy(candidate,q[:,0],q[:,1])).sum())
    stats['fitted_area']=float(candidate.area)
    return candidate,stats


def roof_heights(samples, xy, tightness):
    d,idx=cKDTree(samples[:,:2]).query(xy,k=min(16,len(samples)))
    if d.ndim==1:d=d[:,None];idx=idx[:,None]
    local=samples[idx,2];weights=1/np.maximum(d,.15)**2
    weights*=local>=np.quantile(local,.8,axis=1)[:,None]-3
    z=np.sum(weights*local,axis=1)/weights.sum(axis=1)
    z=tightness*z+(1-tightness)*np.quantile(local,.75,axis=1)
    # Preserve supported samples at adaptive roof vertices, including roof breaks.
    anchor=(d[:,0]<.05)&(local[:,0]>=np.quantile(local,.8,axis=1)-3)
    z[anchor]=local[anchor,0]
    return z
