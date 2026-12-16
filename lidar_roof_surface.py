"""Footprint-supported walls, sampled LiDAR roofs and regularized other features."""
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import box
from scipy.interpolate import RegularGridInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter, median_filter, label
from scipy.spatial import cKDTree
import triangle
from lidar_building_mesh import ground_grid, lidar_bounds, load_footprints


DEFAULT_RESOLUTION = 80
DEFAULT_TIGHTNESS = 0.85
DEFAULT_REFINEMENT = 2


def validate_settings(resolution, tightness, refinement):
    """Validate controls before reading data or creating output directories."""
    if not isinstance(resolution, (int, np.integer)) or isinstance(resolution, bool):
        raise ValueError('resolution must be an integer')
    if not np.isfinite(tightness) or not 0 <= tightness <= 1:
        raise ValueError('tightness must be finite and between 0 and 1')
    if not isinstance(refinement, (int, np.integer)) or isinstance(refinement, bool) or refinement not in (1, 2):
        raise ValueError('refinement must be 1 or 2')
    n = int(resolution * refinement)
    if not 16 <= n <= 512:
        raise ValueError('effective resolution must be 16–512')
    return n


class PointIndex:
    """Query a cloud's bounding rectangles without rescanning every return."""
    def __init__(self, xy):
        self.xy = xy
        self.tree = cKDTree(xy)

    def within_bounds(self, bounds):
        xmin, ymin, xmax, ymax = bounds
        center = ((xmin + xmax) / 2, (ymin + ymax) / 2)
        # Allow roundoff at large projected coordinates, then apply exact bounds.
        radius = max(xmax - xmin, ymax - ymin) / 2
        radius += np.finfo(float).eps * max(1, *map(abs, bounds)) * 4
        ids = np.sort(np.asarray(self.tree.query_ball_point(center, radius, p=np.inf), dtype=np.intp))
        q = self.xy[ids]
        return ids[(q[:, 0] >= xmin) & (q[:, 0] <= xmax) & (q[:, 1] >= ymin) & (q[:, 1] <= ymax)]


def clean_field(z, sigma):
    """Suppress isolated spikes, then regularize at a bounded grid resolution."""
    med=median_filter(z,size=3,mode='nearest')
    spikes=z>med+np.maximum(3.,np.abs(med)*.1)
    return gaussian_filter(np.where(spikes,med,z),sigma,mode='nearest'),int(spikes.sum())


def simplify_components(top, ground, x, y, protected):
    """Round complex residuals without replacing known infrastructure shapes."""
    yy,xx=np.meshgrid(y,x,indexing='ij')
    components,_=label(top-ground>3)
    primitives=0
    sizes=np.bincount(components.ravel())
    candidates=np.flatnonzero((sizes>80)&(sizes<top.size*.015))
    for i in candidates[candidates!=0]:
        mask=components==i
        if np.any(protected[mask]):continue
        rows,cols=np.where(mask)
        cy,cx=np.mean(rows),np.mean(cols);ry=max(np.ptp(rows)/2,1);rx=max(np.ptp(cols)/2,1)
        radius=((yy-y[0])/(y[1]-y[0])-cy)**2/ry**2+((xx-x[0])/(x[1]-x[0])-cx)**2/rx**2
        height=float(np.quantile((top-ground)[mask],.9))
        top[mask]=ground[mask]+height*np.sqrt(np.maximum(0,1-radius[mask]));primitives+=1
    return top,primitives


def wall_mesh(points, groups, footprints, resolution=DEFAULT_RESOLUTION, tightness=DEFAULT_TIGHTNESS, refinement=DEFAULT_REFINEMENT):
    n=validate_settings(resolution,tightness,refinement)
    x,y,g=ground_grid(points,groups,n)
    ground=RegularGridInterpolator((y,x),g,bounds_error=False,fill_value=None)
    low=np.array([x[0],y[0]]);span=np.array([np.ptp(x),np.ptp(y)])
    cell=max(span)/(n-1)
    yy,xx=np.meshgrid(y,x,indexing='ij');query=np.c_[xx.ravel(),yy.ravel()]
    valid=groups!=6;p=points[valid];gr=groups[valid]
    bins=np.clip(np.rint((p[:,:2]-low)/span*(n-1)).astype(int),0,n-1)
    top=np.full((n,n),-np.inf);np.maximum.at(top,(bins[:,1],bins[:,0]),p[:,2])
    occupied=np.isfinite(top)
    if not occupied.all():
        nearest=NearestNDInterpolator(query[occupied.ravel()],top[occupied])
        top[~occupied]=nearest(query[~occupied.ravel()])
    top,spikes=clean_field(top,1.8-1.2*tightness)
    protected=np.zeros_like(top,dtype=bool)
    strong=np.isin(gr,(2,3,5))  # Do not round known infrastructure into primitives.
    protected[bins[strong,1],bins[strong,0]]=True
    top,primitives=simplify_components(top,g,x,y,protected)
    surface=RegularGridInterpolator((y,x),np.maximum(top,g),bounds_error=False,fill_value=None)
    supported=[];rejected=[]
    index=PointIndex(p[:,:2]) if footprints else None
    for f in footprints:
        geom=f['geometry']; xmin,ymin,xmax,ymax=geom.bounds
        ids=index.within_bounds(geom.bounds)
        ids=ids[shapely.contains_xy(geom,p[ids,0],p[ids,1])]
        elevated=ids[np.isin(gr[ids],(0,5))&(p[ids,2]>ground(p[ids][:,[1,0]])+2)]
        # A floor shadow is a deficit of classified-ground density compared to
        # a local ring, not an optical shadow inferred from an aerial image.
        ring=geom.buffer(max(3.,cell)).difference(geom)
        ri=index.within_bounds(ring.bounds);ri=ri[gr[ri]==1]
        ring_count=int(shapely.contains_xy(ring,p[ri,0],p[ri,1]).sum())
        density=ring_count/max(ring.area,1)
        floor_density=np.count_nonzero(gr[ids]==1)/max(geom.area,1)
        shadow=floor_density/max(density,1e-9)
        coverage=0 if len(elevated)<4 else float(np.prod(np.ptp(p[elevated,:2],axis=0))/max((xmax-xmin)*(ymax-ymin),1))
        if len(elevated)<4 or coverage<.1 or density==0 or shadow>.85:
            rejected.append({'id':f['id'],'elevated_returns':len(elevated),'coverage':coverage,'floor_density_ratio':shadow});continue
        roof=p[elevated]
        # Upper XY samples reject wall returns at the same local roof position.
        bins_roof=np.floor((roof[:,:2]-low)/max(cell*.5,.5)).astype(int)
        _,inverse=np.unique(bins_roof,axis=0,return_inverse=True)
        heights=np.full(inverse.max()+1,-np.inf);np.maximum.at(heights,inverse,roof[:,2])
        winners=np.full(len(heights),len(roof));topids=np.flatnonzero(roof[:,2]==heights[inverse]);np.minimum.at(winners,inverse[topids],topids)
        samples=roof[winners]
        if len(samples)>=8:
            _,neighbours=cKDTree(samples[:,:2]).query(samples[:,:2],k=8)
            median=np.median(samples[neighbours,2],axis=1)
            keep=(samples[:,2]<=median+5)&(samples[:,2]>=median-3)
            if keep.sum()>=4:samples=samples[keep]
        f=dict(f);f.update(samples=samples,shadow=shadow,coverage=coverage);supported.append(f)
    domain=box(x[0],y[0],x[-1],y[-1]);coords=[];segments=[];lookup={}
    def node(q):
        key=tuple(np.round(np.asarray(q)-low,5))
        if key not in lookup:lookup[key]=len(coords);coords.append(key)
        return lookup[key]
    for geom in [domain]+[f['geometry'] for f in supported]:
        for ring in [geom.exterior]+list(geom.interiors):
            a=np.asarray(ring.coords)
            for u,v in zip(a,a[1:]):
                steps=max(1,int(np.ceil(np.linalg.norm(v-u)/max(cell*.6,.5))))
                line=np.linspace(u,v,steps+1)
                for u1,v1 in zip(line,line[1:]):segments.append([node(u1),node(v1)])
    for q in query:node(q)
    result=triangle.triangulate({'vertices':np.array(coords),'segments':np.array(segments)},'pQ')
    xy=result['vertices']+low;tri=result['triangles'];labels=np.full(len(tri),-1,dtype=int)
    center=xy[tri].mean(axis=1)
    for i,f in enumerate(supported):labels[shapely.contains_xy(f['geometry'],center[:,0],center[:,1])]=i
    base=surface(xy[:,[1,0]])
    ground_z=ground(xy[:,[1,0]])
    xy_points=shapely.points(xy[:,0],xy[:,1]) if supported else None
    roofs={}
    collar=max(.5,cell*(1.3-.6*tightness)); merged=0
    for i,f in enumerate(supported):
        used=np.unique(tri[labels==i]);samples=f['samples'];tree=cKDTree(samples[:,:2])
        d,idx=tree.query(xy[used],k=min(16,len(samples)))
        if d.ndim==1:d=d[:,None];idx=idx[:,None]
        weights=1/np.maximum(d,.15)**2
        local=samples[idx,2]
        # Prefer the upper local cluster so facade hits do not pull eaves down.
        weights*=local>=np.quantile(local,.8,axis=1)[:,None]-3
        z=np.sum(weights*local,axis=1)/weights.sum(axis=1)
        # Neighbour filtering removes isolated high spikes without imposing a
        # common roof elevation. Conservative tightening blends toward local max.
        z=tightness*z+(1-tightness)*np.quantile(local,.75,axis=1)
        roofs[i]=dict(zip(used,np.maximum(z,ground_z[used]+.2)))
        near=shapely.dwithin(f['geometry'],xy_points,collar)
        roofnodes=np.zeros(len(xy),bool);roofnodes[used]=True
        # Merge the narrow footprint collar into the supported wall base. The
        # original returns are retained in preprocessed/points.npz for auditing.
        near|=roofnodes;merged+=int(near.sum());base[near]=ground_z[near]
    vertices=np.c_[xy,base].tolist();faces=[];roofnodes={}
    def roofnode(i,j):
        key=(int(i),int(j))
        if key not in roofnodes:roofnodes[key]=len(vertices);vertices.append([*xy[j],roofs[i][j]])
        return roofnodes[key]
    for face,i in zip(tri,labels):faces.append(list(face) if i<0 else [roofnode(i,j) for j in face])
    edges={}
    for face,i in zip(tri,labels):
        for a,b in ((face[0],face[1]),(face[1],face[2]),(face[2],face[0])):
            key=tuple(sorted((int(a),int(b))))
            if key not in edges:edges[key]=(int(a),int(b),int(i));continue
            u,v,prior=edges.pop(key)
            if prior==i:continue
            if prior>=0 and i>=0:raise ValueError('Overlapping supported footprints')
            if i>=0:u,v,prior=int(a),int(b),int(i)
            r0,r1=roofnode(prior,u),roofnode(prior,v);faces.extend([[r0,u,v],[r0,v,r1]])
    boundary=np.unique(np.array(list(edges)).ravel()); c=xy[boundary].mean(axis=0)
    perimeter=boundary[np.argsort(np.arctan2(xy[boundary,1]-c[1],xy[boundary,0]-c[0]))]
    stats={'supported_buildings':len(supported),'rejected_buildings':rejected,'roof_model':'local LiDAR upper samples, variable height',
           'buildings':[{'id':f['id'],'source':f['source'],'floor_density_ratio':f['shadow'],'coverage':f['coverage']} for f in supported],
           'spike_cells_removed':spikes,'primitive_components':primitives,'merged_collar_vertices':merged,
           'tightness':tightness,'refinement':refinement,'effective_resolution':n,
           'note':'Regularized approximation: smoothing and wall-collar merging can move surfaces through returns. Inspect signed difference maps.'}
    return np.array(vertices),np.array(faces),perimeter,(x,y,top),stats


def generate_wall_surface(input_path,output_dir,*,resolution=DEFAULT_RESOLUTION,tightness=DEFAULT_TIGHTNESS,refinement=DEFAULT_REFINEMENT):
    from lidar_surface import _write_footprint_stl,_write_footprint_preview
    validate_settings(resolution,tightness,refinement)
    p=Path(input_path);out=Path(output_dir)
    if out.exists():raise ValueError('Choose a new output directory')
    with np.load(p) as a:points=a['points'];groups=a['classification_group']
    meta=json.loads((p.parent/'metadata.json').read_text());lo,hi=lidar_bounds(points,groups)
    loaded=load_footprints(p.parent,meta.get('crs_wkt') or meta['crs'],(*lo,*hi))
    if loaded is None:loaded=([],{})
    v,f,perimeter,(x,y,z),stats=wall_mesh(points,groups,loaded[0],resolution,tightness,refinement)
    origin=[float(x[0]),float(y[0]),float(v[:,2].min())];out.mkdir(parents=True)
    np.savez_compressed(out/'surface.npz',vertices=v,faces=f,perimeter=perimeter,x=x,y=y,z=z)
    _write_footprint_stl(out/'surface.stl',v,f,origin);_write_footprint_preview(out/'surface.png',v,f)
    result={'mesh_origin':origin,'triangle_count':len(f),'footprint_guidance':stats,'input_point_count':len(points),'mesh_type':'lidar-roof-footprint-walls','units':{'x':'m','y':'m','z':'m'}}
    (out/'surface_metadata.json').write_text(json.dumps(result,indent=2)+'\n');return result
