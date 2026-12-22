"""Footprint-supported walls, sampled LiDAR roofs and regularized other features."""
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import box
from shapely.strtree import STRtree
from scipy.interpolate import RegularGridInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter, median_filter, label
from scipy.spatial import cKDTree
import triangle
from lidar_building_mesh import ground_grid, lidar_bounds, load_footprints
from lidar_wall_fit import roof_samples,fit_outline,roof_heights


DEFAULT_RESOLUTION = 100
DEFAULT_TIGHTNESS = 0.85
DEFAULT_REFINEMENT = 2
WALL_SUPPORT_RING_M = 5.0
WALL_SEARCH_DISTANCE_M = 4.0
WALL_EVIDENCE_CELL_M = 1.0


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
        # Keep feature acceptance in physical units.  Coupling this ring to the
        # output grid made a resolution change silently accept/reject different
        # buildings, which invalidated geometry comparisons.
        ring=geom.buffer(WALL_SUPPORT_RING_M).difference(geom)
        ri=index.within_bounds(ring.bounds);ri=ri[gr[ri]==1]
        ring_count=int(shapely.contains_xy(ring,p[ri,0],p[ri,1]).sum())
        density=ring_count/max(ring.area,1)
        floor_density=np.count_nonzero(gr[ids]==1)/max(geom.area,1)
        shadow=floor_density/max(density,1e-9)
        coverage=0 if len(elevated)<4 else float(np.prod(np.ptp(p[elevated,:2],axis=0))/max((xmax-xmin)*(ymax-ymin),1))
        if len(elevated)<4 or coverage<.1 or density==0 or shadow>.85:
            rejected.append({'id':f['id'],'elevated_returns':len(elevated),'coverage':coverage,'floor_density_ratio':shadow});continue
        roof=p[elevated]
        samples=roof_samples(roof,low,max(cell*.5,.5))
        f=dict(f);f.update(samples=samples,shadow=shadow,coverage=coverage);supported.append(f)
    domain=box(x[0],y[0],x[-1],y[-1])
    for i,f in enumerate(supported):
        neighbors=[other['geometry'] for j,other in enumerate(supported) if j!=i]
        fitted,fit=fit_outline(f['geometry'],f['samples'],p,gr,index,ground,neighbors,
                               max_shift=WALL_SEARCH_DISTANCE_M,spacing=WALL_EVIDENCE_CELL_M)
        if not domain.contains(fitted):fitted=f['geometry'];fit['attached_returns']=0;fit['fitted_area']=float(fitted.area)
        snapped=shapely.set_precision(fitted,.01)
        if snapped.geom_type=='MultiPolygon':snapped=max(snapped.geoms,key=lambda part:part.intersection(f['geometry']).area)
        if snapped.is_empty:snapped=f['geometry']
        f['geometry']=snapped;fit['fitted_area']=float(snapped.area);f['wall_fit']=fit
        ids=index.within_bounds(fitted.bounds)
        ids=ids[shapely.contains_xy(fitted,p[ids,0],p[ids,1])]
        ids=ids[np.isin(gr[ids],(0,5))&(p[ids,2]>ground(p[ids][:,[1,0]])+2)]
        f['samples']=roof_samples(p[ids],low,max(.5,min(cell*.5,1.5)))
    # Preserve coherent but unattached elevated features beside a wall as their
    # own measured surface constraints. Ambiguous evidence must not be deleted.
    guard_ids=[]
    for f in supported:
        halo=f['geometry'].buffer(min(3.,cell))
        ids=index.within_bounds(halo.bounds)
        ids=ids[np.isin(gr[ids],(0,5))]
        q=p[ids]
        ids=ids[shapely.contains_xy(halo,q[:,0],q[:,1])&(q[:,2]>ground(q[:,[1,0]])+2)]
        guard_ids.extend(ids)
    guards=np.empty((0,3))
    if guard_ids:
        ids=np.unique(guard_ids);q=p[ids]
        outlines=STRtree([f['geometry'] for f in supported]);inside=np.zeros(len(q),bool)
        hit=outlines.query(shapely.points(q[:,0],q[:,1]),predicate='dwithin',distance=.02)
        if hit.size:inside[np.unique(hit[0])]=True
        q=q[~inside]
        if len(q):
            guards=roof_samples(q,low,max(.5,min(1.,cell*.25)))
            if len(guards)>=3:
                distances,nn=cKDTree(guards[:,:2]).query(guards[:,:2],k=min(5,len(guards)))
                consistent=(distances<=2)&(np.abs(guards[nn,2]-guards[:,None,2])<=3)
                guards=guards[consistent.sum(axis=1)>=3]
            else:guards=np.empty((0,3))
    coords=[];segments=[];lookup={}
    def node(q):
        key=tuple(np.round(np.asarray(q)-low,3))
        if key not in lookup:lookup[key]=len(coords);coords.append(key)
        return lookup[key]
    for geom in [domain]+[f['geometry'] for f in supported]:
        for ring in [geom.exterior]+list(geom.interiors):
            a=np.asarray(ring.coords)
            for u,v in zip(a,a[1:]):
                steps=max(1,int(np.ceil(np.linalg.norm(v-u)/max(min(cell*.6,1.5),.5))))
                line=np.linspace(u,v,steps+1)
                for u1,v1 in zip(line,line[1:]):
                    a1,b1=node(u1),node(v1)
                    if a1!=b1:segments.append([a1,b1])
    for q in query:node(q)
    adaptive=0
    for f in supported:
        samples=f['samples'];_,nn=cKDTree(samples[:,:2]).query(samples[:,:2],k=min(8,len(samples)))
        if nn.ndim==1:nn=nn[:,None]
        varying=np.ptp(samples[nn,2],axis=1)>1
        interior=f['geometry'].buffer(-.15)
        varying &= shapely.contains_xy(interior,samples[:,0],samples[:,1])
        for q in samples[varying,:2]:node(q);adaptive+=1
    guard_nodes={}
    for gx,gy,gz in guards:guard_nodes[node((gx,gy))]=float(gz)
    result=triangle.triangulate({'vertices':np.array(coords),'segments':np.array(segments)},'pQ')
    xy=result['vertices']+low;tri=result['triangles'];labels=np.full(len(tri),-1,dtype=int)
    center=xy[tri].mean(axis=1)
    for i,f in enumerate(supported):labels[shapely.contains_xy(f['geometry'],center[:,0],center[:,1])]=i
    base=surface(xy[:,[1,0]])
    ground_z=ground(xy[:,[1,0]])
    for node_id,height in guard_nodes.items():base[node_id]=max(base[node_id],height)
    roofs={}
    wall_base_vertices=0
    for i,f in enumerate(supported):
        used=np.unique(tri[labels==i])
        z=roof_heights(f['samples'],xy[used],tightness)
        roofs[i]=dict(zip(used,np.maximum(z,ground_z[used]+.2)))
        # Only the supported wall's own base is grounded. Exterior returns are
        # never unconditionally lowered; accepted attachments changed the outline.
        base[used]=ground_z[used];wall_base_vertices+=len(used)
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
           'buildings':[{'id':f['id'],'source':f['source'],'floor_density_ratio':f['shadow'],'coverage':f['coverage'],'wall_fit':f['wall_fit'],'fitted_outline_xy':json.loads(shapely.to_geojson(f['geometry']))} for f in supported],
           'spike_cells_removed':spikes,'primitive_components':primitives,'merged_collar_vertices':0,'grounded_building_vertices':wall_base_vertices,'adaptive_roof_vertices':adaptive,'unattached_feature_guards':len(guard_nodes),
           'tightness':tightness,'refinement':refinement,'effective_resolution':n,
           'wall_support_ring_m':WALL_SUPPORT_RING_M,'wall_search_distance_m':WALL_SEARCH_DISTANCE_M,'wall_evidence_cell_m':WALL_EVIDENCE_CELL_M,
           'note':'Regularized approximation: bounded LiDAR-supported outline fitting and smoothing can move surfaces through returns. Inspect signed difference maps.'}
    return np.array(vertices),np.array(faces),perimeter,(x,y,top),stats


def generate_wall_surface(input_path,output_dir,*,resolution=DEFAULT_RESOLUTION,tightness=DEFAULT_TIGHTNESS,refinement=DEFAULT_REFINEMENT,bridge_options=None):
    from lidar_surface import _write_footprint_stl,_write_footprint_preview
    from lidar_bridge import BridgeOptions,reconstruct,apply_components,combine_surface
    validate_settings(resolution,tightness,refinement)
    options=bridge_options or BridgeOptions();options.validate()
    p=Path(input_path);out=Path(output_dir)
    if out.exists():raise ValueError('Choose a new output directory')
    with np.load(p) as a:points=a['points'];groups=a['classification_group']
    meta=json.loads((p.parent/'metadata.json').read_text());lo,hi=lidar_bounds(points,groups)
    loaded=load_footprints(p.parent,meta.get('crs_wkt') or meta['crs'],(*lo,*hi))
    if loaded is None:loaded=([],{})
    v,f,perimeter,(x,y,z),stats=wall_mesh(points,groups,loaded[0],resolution,tightness,refinement)
    bridge=reconstruct(points,groups,loaded[0],options)
    extras={};component_stats=None
    if bridge is not None:
        v,component_stats=apply_components(v,f,perimeter,(x,y,z),points,groups,stats['buildings'],bridge,tightness)
        v,f,solid,floor=combine_surface(v,f,perimeter,bridge)
        mesh=solid.to_mesh64()
        extras={'solid_vertices':np.asarray(mesh.vert_properties)[:,:3]+bridge['origin'],
                'solid_faces':np.asarray(mesh.tri_verts),'solid_floor':floor+bridge['origin'][2]}
    origin=[float(x[0]),float(y[0]),float(v[:,2].min())];out.mkdir(parents=True)
    if bridge is not None:
        from lidar_mesh_volume import conform_stl_facets
        local=(v-np.asarray(origin)).astype(np.float32)
        facets=conform_stl_facets(local[f])
        local,inverse=np.unique(facets.reshape(-1,3),axis=0,return_inverse=True)
        v=local.astype(float)+origin;f=inverse.reshape(-1,3)
        perimeter=np.empty(0,dtype=np.int64)
    np.savez_compressed(out/'surface.npz',vertices=v,faces=f,perimeter=perimeter,x=x,y=y,z=z,**extras)
    _write_footprint_stl(out/'surface.stl',v,f,origin);_write_footprint_preview(out/'surface.png',v,f)
    result={'crs':meta.get('crs_wkt') or meta['crs'],'mesh_origin':origin,'triangle_count':len(f),'footprint_guidance':stats,'input_point_count':len(points),'mesh_type':'lidar-roof-footprint-walls','units':{'x':'m','y':'m','z':'m'}}
    if component_stats is not None:
        result['bridge_components']=component_stats
        result['mesh_type']='lidar-component-surface'
    (out/'surface_metadata.json').write_text(json.dumps(result,indent=2)+'\n');return result
