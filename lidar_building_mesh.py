"""Build a LiDAR-supported 2.5D surface with footprint-aligned vertical walls."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator, NearestNDInterpolator
import shapely
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree
import triangle


def _polygons(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == 'Polygon':
        return [geom]
    if hasattr(geom,'geoms'):
        return [p for item in geom.geoms for p in _polygons(item)]
    return []


def load_footprints(folder, crs, bounds):
    """Return disjoint, fully interior Microsoft polygons, then OSM fallbacks."""
    folder=Path(folder)
    ms_path=folder/'microsoft_buildings.geojson'; osm_path=folder/'osm_features.geojson'
    if not ms_path.exists() and not osm_path.exists(): return None
    tx=Transformer.from_crs(4326,crs,always_xy=True).transform
    area=box(*bounds); ms=[]; osm=[]; stats={'microsoft_candidates':0,'osm_candidates':0,'rejected_boundary_or_invalid':0,'rejected_overlap':0}
    for source,path,target in (('microsoft',ms_path,ms),('osm',osm_path,osm)):
        if not path.is_file(): continue
        doc=json.loads(path.read_text())
        for feature in doc.get('features',[]):
            tags=feature.get('properties',{}).get('tags',{})
            if source=='osm' and tags.get('building') in (None,'no'): continue
            geom=shape(feature.get('geometry'))
            if geom.geom_type not in ('Polygon','MultiPolygon') or geom.is_empty or not geom.is_valid: continue
            geom=transform(tx,geom)
            for part in _polygons(geom):
                if part.area < 1.0 or not area.contains(part) or part.distance(area.boundary) < 0.01:
                    stats['rejected_boundary_or_invalid']+=1;continue
                target.append({'id':feature.get('id'),'source':source,'geometry':part})
                stats[source+'_candidates']+=1
    # Avoid conflicting contours and sliver walls. Microsoft wins even if it
    # is subsequently rejected for lack of LiDAR height evidence.
    all_ms=unary_union([p['geometry'] for p in ms]) if ms else None
    accepted=[]
    for item in ms+osm:
        g=item['geometry']
        if item['source']=='osm' and all_ms is not None and g.intersects(all_ms):
            stats['rejected_overlap']+=1;continue
        if any(g.distance(prev['geometry']) < .001 for prev in accepted):
            stats['rejected_overlap']+=1;continue
        accepted.append(item)
    return accepted,stats


def ground_grid(points, groups, resolution):
    from lidar_preprocess import make_preview
    ground=points[groups==1]
    if len(ground)<3: raise ValueError('Footprint surface requires classified LiDAR ground returns')
    preview=make_preview(ground,max(8,resolution),1)
    z=preview.z.copy(); yy,xx=np.meshgrid(preview.y,preview.x,indexing='ij')
    valid=np.isfinite(z)
    if valid.sum()<3: raise ValueError('Insufficient ground coverage for footprint surface')
    if not valid.all():
        fill=NearestNDInterpolator(np.column_stack((xx[valid],yy[valid])),z[valid])
        z[~valid]=fill(xx[~valid],yy[~valid])
    return preview.x,preview.y,z


def footprint_mesh(points, groups, footprints, stats, resolution):
    """Triangulate footprint constraints; use only LiDAR-supported roof heights."""
    if groups is None or groups.shape != (len(points),): raise ValueError('Footprint surface requires point classification groups')
    x,y,ground=ground_grid(points,groups,resolution)
    bounds=(float(x[0]),float(y[0]),float(x[-1]),float(y[-1]))
    terrain=RegularGridInterpolator((y,x),ground,bounds_error=False,fill_value=None)
    # Only building/unclassified returns at least 2 m above LiDAR ground can
    # support a roof. Ground, known vegetation, bridge and noise remain distinct.
    max_z=np.full(len(footprints),-np.inf);counts=np.zeros(len(footprints),dtype=np.int64)
    support_min=np.full((len(footprints),2),np.inf)
    support_max=np.full((len(footprints),2),-np.inf)
    stats['ground_returns']=int(np.count_nonzero(groups==1))
    stats['eligible_non_ground_returns']=int(np.count_nonzero(np.isin(groups,(0,5))))
    stats['minimum_roof_returns']=4
    stats['minimum_support_bbox_fraction']=0.05
    if footprints:
        tree=STRtree([f['geometry'] for f in footprints])
        for start in range(0,len(points),300_000):
            p=points[start:start+300_000];g=groups[start:start+len(p)]
            candidates=np.flatnonzero(np.isin(g,(0,5)))
            if not len(candidates): continue
            hits=tree.query(shapely.points(p[candidates,0],p[candidates,1]),predicate='intersects')
            if hits.size==0:continue
            ids=candidates[hits[0]]; fi=hits[1]
            inside_domain=(p[ids,0]>=x[0])&(p[ids,0]<=x[-1])&(p[ids,1]>=y[0])&(p[ids,1]<=y[-1])
            ids,fi=ids[inside_domain],fi[inside_domain]
            if not len(ids):continue
            gz=terrain(np.column_stack((p[ids,1],p[ids,0])))
            ok=p[ids,2]>=gz+2.0
            selected, feature_ids=ids[ok],fi[ok]
            np.add.at(counts,feature_ids,1);np.maximum.at(max_z,feature_ids,p[selected,2])
            for axis in range(2):
                np.minimum.at(support_min[:,axis],feature_ids,p[selected,axis])
                np.maximum.at(support_max[:,axis],feature_ids,p[selected,axis])
    supported=[]
    for i,f in enumerate(footprints):
        if counts[i]<4:
            stats['insufficient_lidar']=stats.get('insufficient_lidar',0)+1;continue
        bx1,by1,bx2,by2=f['geometry'].bounds
        coverage=float(np.prod(support_max[i]-support_min[i])/((bx2-bx1)*(by2-by1)))
        if coverage<0.05:
            stats['insufficient_spatial_support']=stats.get('insufficient_spatial_support',0)+1;continue
        boundary=np.asarray(f['geometry'].exterior.coords)
        ground_at_boundary=terrain(boundary[:,[1,0]])
        if max_z[i] <= float(np.max(ground_at_boundary))+0.05:
            stats['invalid_roof_height']=stats.get('invalid_roof_height',0)+1;continue
        f=dict(f);f['roof_z']=float(max_z[i]);f['roof_returns']=int(counts[i]);f['support_bbox_fraction']=coverage;supported.append(f)
    stats['supported_buildings']=len(supported)
    stats['buildings']=[{'id':f['id'],'source':f['source'],'roof_z_m':f['roof_z'],'roof_returns':f['roof_returns'],'support_bbox_fraction':f['support_bbox_fraction']} for f in supported]

    # Build a planar straight-line graph. Polygon boundaries are constraints;
    # exact footprint edges separate horizontal roof and ground triangles.
    domain=box(*bounds)
    linework=unary_union([domain.boundary]+[f['geometry'].boundary for f in supported])
    lines=list(linework.geoms) if hasattr(linework,'geoms') else [linework]
    origin_xy=np.array([x[0],y[0]])
    coords=[]; segments=[]; lookup={}
    def vertex(xy):
        key=tuple(np.round(np.asarray(xy)[:2]-origin_xy,6))
        if key not in lookup:
            lookup[key]=len(coords);coords.append(key)
        return lookup[key]
    for line in lines:
        arr=list(line.coords)
        for a,b in zip(arr,arr[1:]):
            u,v=vertex(a),vertex(b)
            if u!=v:segments.append((u,v))
    for yy in y:
        for xx in x: vertex((xx,yy))
    result=triangle.triangulate({'vertices':np.asarray(coords),'segments':np.asarray(segments,dtype=np.int32)},'pQ')
    if 'triangles' not in result: raise ValueError('Constrained footprint triangulation failed')
    xy=result['vertices']+origin_xy; tri=result['triangles'].astype(np.int64)
    # Ensure every triangulation face is upward-facing.
    p0,p1,p2=xy[tri[:,0]],xy[tri[:,1]],xy[tri[:,2]]
    cross=(p1[:,0]-p0[:,0])*(p2[:,1]-p0[:,1])-(p1[:,1]-p0[:,1])*(p2[:,0]-p0[:,0])
    if np.any(np.abs(cross)<1e-10): raise ValueError('Degenerate footprint triangles')
    tri[cross<0]=tri[cross<0][:,[0,2,1]]
    labels=np.full(len(tri),-1,dtype=np.int32)
    if supported:
        centroids=xy[tri].mean(axis=1)
        tree=STRtree([f['geometry'] for f in supported])
        hits=tree.query(shapely.points(centroids[:,0],centroids[:,1]),predicate='within')
        labels[hits[0]]=hits[1]
    base_z=terrain(xy[:,[1,0]])
    # Enforce every classified ground return against the actual constrained
    # triangles. A point's positive deficit is applied to all three corners,
    # so every affected barycentric surface rises by at least that deficit.
    tri_tree=STRtree(shapely.polygons(xy[tri]))
    lifts=np.zeros(len(xy),dtype=float)
    ground_points=points[groups==1]
    worst=0.0
    for start in range(0,len(ground_points),250_000):
        chunk=ground_points[start:start+250_000]
        hits=tri_tree.query(shapely.points(chunk[:,0],chunk[:,1]),predicate='intersects')
        if hits.size==0: continue
        point_ids, face_ids=hits; nodes=tri[face_ids]; verts=xy[nodes]; pxy=chunk[point_ids,:2]
        det=(verts[:,1,1]-verts[:,2,1])*(verts[:,0,0]-verts[:,2,0])+(verts[:,2,0]-verts[:,1,0])*(verts[:,0,1]-verts[:,2,1])
        a=((verts[:,1,1]-verts[:,2,1])*(pxy[:,0]-verts[:,2,0])+(verts[:,2,0]-verts[:,1,0])*(pxy[:,1]-verts[:,2,1]))/det
        b=((verts[:,2,1]-verts[:,0,1])*(pxy[:,0]-verts[:,2,0])+(verts[:,0,0]-verts[:,2,0])*(pxy[:,1]-verts[:,2,1]))/det
        predicted=a*base_z[nodes[:,0]]+b*base_z[nodes[:,1]]+(1-a-b)*base_z[nodes[:,2]]
        deficit=np.maximum(chunk[point_ids,2]-predicted,0)
        worst=max(worst,float(deficit.max(initial=0)))
        for column in range(3):np.maximum.at(lifts,nodes[:,column],deficit)
    base_z+=lifts
    stats['max_ground_deficit_before_correction_m']=worst
    stats['ground_vertices_raised']=int(np.count_nonzero(lifts))
    for i,building in enumerate(supported):
        used=np.unique(tri[labels==i])
        if len(used) and base_z[used].max() >= building['roof_z']-0.05:
            raise ValueError('LiDAR ground correction conflicts with a building roof; increase resolution or inspect the footprint')
    vertices=np.column_stack((xy,base_z)).tolist(); roof_nodes={}; faces=[]
    def roof_vertex(feature,index):
        key=(int(feature),int(index))
        if key not in roof_nodes:
            roof_nodes[key]=len(vertices);vertices.append([xy[index,0],xy[index,1],supported[feature]['roof_z']])
        return roof_nodes[key]
    for face,label in zip(tri,labels):
        faces.append([int(v) for v in face] if label<0 else [roof_vertex(label,v) for v in face])
    edge_map={}
    for face,label in zip(tri,labels):
        for a,b in ((face[0],face[1]),(face[1],face[2]),(face[2],face[0])):
            key=(min(int(a),int(b)),max(int(a),int(b)))
            if key not in edge_map:edge_map[key]=(int(a),int(b),int(label))
            else:
                u,v,prior=edge_map.pop(key)
                if prior==label:continue
                if prior>=0 and label>=0: raise ValueError('Touching building footprints cannot share a wall')
                if label>=0: u,v=int(a),int(b); prior=int(label)
                r0,r1=roof_vertex(prior,u),roof_vertex(prior,v)
                faces.extend(([r0,u,v],[r0,v,r1]))
    # Boundary of the rectangular triangulation, ordered counter-clockwise.
    boundary=set(v for pair in edge_map for v in pair)
    tol=1e-4
    if any(not (abs(xy[v,0]-x[0])<tol or abs(xy[v,0]-x[-1])<tol or abs(xy[v,1]-y[0])<tol or abs(xy[v,1]-y[-1])<tol) for v in boundary):
        raise ValueError('Footprint triangulation left an interior boundary')
    south=sorted((v for v in boundary if abs(xy[v,1]-y[0])<tol),key=lambda v:xy[v,0])
    east=sorted((v for v in boundary if abs(xy[v,0]-x[-1])<tol and v not in south),key=lambda v:xy[v,1])
    north=sorted((v for v in boundary if abs(xy[v,1]-y[-1])<tol and v not in east),key=lambda v:-xy[v,0])
    west=sorted((v for v in boundary if abs(xy[v,0]-x[0])<tol and v not in south and v not in north),key=lambda v:-xy[v,1])
    perimeter=np.array(south+east+north+west,dtype=np.int64)
    if len(perimeter)!=len(boundary):raise ValueError('Could not construct a unique perimeter')
    return np.asarray(vertices,dtype=np.float64),np.asarray(faces,dtype=np.int64),perimeter,(x,y,ground),stats
