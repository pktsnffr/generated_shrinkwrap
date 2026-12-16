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


def lidar_bounds(points, groups):
    """Include all non-noise returns and a small STL-rounding margin."""
    observed=points[groups!=6]
    if not len(observed): raise ValueError('No non-noise LiDAR returns available')
    low=observed[:,:2].min(axis=0);high=observed[:,:2].max(axis=0)
    margin=max(.01,float(np.max(high-low))*1e-6)
    return low-margin, high+margin


def ground_grid(points, groups, resolution):
    from lidar_preprocess import make_preview
    ground=points[groups==1]
    if len(ground)<3: raise ValueError('Footprint surface requires classified LiDAR ground returns')
    # A cell-high ground baseline fills depressions before contact correction.
    # Seed from the low measured ground instead; all non-noise returns still
    # constrain the final triangles, including elevated ground returns.
    preview=make_preview(ground,max(8,resolution),1,cell_min=True)
    z=preview.z.copy(); yy,xx=np.meshgrid(preview.y,preview.x,indexing='ij')
    valid=np.isfinite(z)
    if valid.sum()<3: raise ValueError('Insufficient ground coverage for footprint surface')
    if not valid.all():
        fill=NearestNDInterpolator(np.column_stack((xx[valid],yy[valid])),z[valid])
        z[~valid]=fill(xx[~valid],yy[~valid])
    low,high=lidar_bounds(points,groups)
    x=np.linspace(low[0],high[0],max(8,resolution))
    y=np.linspace(low[1],high[1],max(8,resolution))
    interp=RegularGridInterpolator((preview.y,preview.x),z,bounds_error=False,fill_value=None)
    yy,xx=np.meshgrid(y,x,indexing='ij')
    # Extend only by nearest edge value outside the measured ground footprint.
    values=interp(np.column_stack((np.clip(yy.ravel(),preview.y[0],preview.y[-1]),
                                   np.clip(xx.ravel(),preview.x[0],preview.x[-1])))).reshape(len(y),len(x))
    return x,y,values


def _stabilize_footprint_boundaries(footprints, points, groups, bounds, stats):
    """Choose tiny footprint offsets clear of returns at binary-STL precision.

    Moving every boundary by a fixed epsilon can simply put a different point
    at the rounded wall. Score several sub-millimetre offsets per building
    against nearby non-noise returns, then use the smallest least-conflicting
    offset that cannot overlap another footprint or leave the domain.
    """
    if not footprints:return footprints
    low=np.array(bounds[:2]);high=np.array(bounds[2:])
    step=float(np.spacing(np.float32(np.max(high-low))))
    guard=1.1*step+2e-6
    if not np.isfinite(step) or step<=0 or guard>=0.001:
        raise ValueError('STL float precision is too coarse for footprint boundaries; split the scan into smaller areas')
    pads=[float(n*step+2e-6) for n in (1,2,3,4,5,6,8,10,12,16) if n*step+2e-6<=0.001]
    domain=box(*bounds); originals=[f['geometry'] for f in footprints]
    candidates=[];candidate_features=[];candidate_pads=[]
    for i,geom in enumerate(originals):
        nearest=min((geom.distance(other) for j,other in enumerate(originals) if i!=j),default=np.inf)
        for pad in pads:
            if 2*pad>=nearest:continue
            expanded=geom.buffer(pad,join_style='mitre',mitre_limit=2)
            if not expanded.is_valid or not domain.contains(expanded):continue
            candidates.append(expanded);candidate_features.append(i);candidate_pads.append(pad)
        if i not in candidate_features:
            candidates.append(geom);candidate_features.append(i);candidate_pads.append(0.0)
    boundaries=[geom.boundary for geom in candidates]
    counts=np.zeros(len(candidates),dtype=np.int64)
    tree=STRtree(boundaries)
    for start in range(0,len(points),250_000):
        p=points[start:start+250_000];g=groups[start:start+len(p)]
        p=p[g!=6]
        if not len(p):continue
        hits=tree.query(shapely.points(p[:,0],p[:,1]),predicate='dwithin',distance=guard)
        if hits.size:np.add.at(counts,hits[1],1)
    result=[];chosen=[]
    for i,f in enumerate(footprints):
        indices=[j for j,k in enumerate(candidate_features) if k==i]
        best=min(indices,key=lambda j:(counts[j],candidate_pads[j]))
        item=dict(f);item['geometry']=candidates[best];result.append(item);chosen.append(best)
    stats['stl_boundary_adjustment']={
        'maximum_offset_m':max(candidate_pads[j] for j in chosen),
        'guard_distance_m':guard,
        'near_boundary_return_count':int(sum(counts[j] for j in chosen)),
    }
    return result


def footprint_mesh(points, groups, footprints, stats, resolution):
    """Triangulate footprint constraints; use only LiDAR-supported roof heights."""
    if groups is None or groups.shape != (len(points),): raise ValueError('Footprint surface requires point classification groups')
    x,y,ground=ground_grid(points,groups,resolution)
    bounds=(float(x[0]),float(y[0]),float(x[-1]),float(y[-1]))
    terrain=RegularGridInterpolator((y,x),ground,bounds_error=False,fill_value=None)
    footprints=_stabilize_footprint_boundaries(footprints,points,groups,bounds,stats)
    # Only building/unclassified returns at least 2 m above LiDAR ground can
    # support a roof. Ground, known vegetation, bridge and noise remain distinct.
    max_z=np.full(len(footprints),-np.inf);max_any=np.full(len(footprints),-np.inf);counts=np.zeros(len(footprints),dtype=np.int64)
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
            candidates=np.flatnonzero(g!=6)
            if not len(candidates): continue
            hits=tree.query(shapely.points(p[candidates,0],p[candidates,1]),predicate='intersects')
            if hits.size==0:continue
            ids=candidates[hits[0]]; fi=hits[1]
            inside_domain=(p[ids,0]>=x[0])&(p[ids,0]<=x[-1])&(p[ids,1]>=y[0])&(p[ids,1]<=y[-1])
            ids,fi=ids[inside_domain],fi[inside_domain]
            if not len(ids):continue
            np.maximum.at(max_any,fi,p[ids,2])
            gz=terrain(np.column_stack((p[ids,1],p[ids,0])))
            ok=np.isin(g[ids],(0,5)) & (p[ids,2]>=gz+2.0)
            selected, feature_ids=ids[ok],fi[ok]
            np.add.at(counts,feature_ids,1);np.maximum.at(max_z,feature_ids,p[selected,2])
            for axis in range(2):
                np.minimum.at(support_min[:,axis],feature_ids,p[selected,axis])
                np.maximum.at(support_max[:,axis],feature_ids,p[selected,axis])
    supported=[]
    for i,f in enumerate(footprints):
        if counts[i]<4:
            stats['insufficient_lidar']=stats.get('insufficient_lidar',0)+1;continue
        if max_any[i] > max_z[i] + 1e-7:
            stats['nonbuilding_return_above_roof']=stats.get('nonbuilding_return_above_roof',0)+1;continue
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

    # Seed the terrain triangulation with local high returns outside buildings.
    # A coarse regular terrain grid alone smears or loses unmapped features.
    relevant_mask=groups!=6
    relevant=points[relevant_mask]
    relevant_groups=groups[relevant_mask]
    inside=np.zeros(len(relevant),dtype=bool)
    if supported:
        building_tree=STRtree([f['geometry'] for f in supported])
        for start in range(0,len(relevant),250_000):
            chunk=relevant[start:start+250_000]
            hit=building_tree.query(shapely.points(chunk[:,0],chunk[:,1]),predicate='intersects')
            if hit.size:inside[start+np.unique(hit[0])]=True
    exterior_points=relevant[~inside]
    exterior_groups=relevant_groups[~inside]
    stats['nonnoise_returns_total']=len(relevant)
    stats['nonnoise_returns_outside_buildings']=len(exterior_points)
    stats['noise_returns_excluded']=int(np.count_nonzero(groups==6))
    # At most about 30k XY cells; the highest eligible return becomes a
    # triangulation vertex, so unmapped tall features remain localized.
    span=np.array([x[-1]-x[0],y[-1]-y[0]])
    spacing=max(float(np.sqrt(np.prod(span)/30000)),0.25)
    grid_shape=np.maximum(np.ceil(span/spacing).astype(int),1)
    grid_size=int(np.prod(grid_shape))
    candidate=np.flatnonzero((exterior_groups!=1)&(exterior_points[:,0]>x[0])&(exterior_points[:,0]<x[-1])&(exterior_points[:,1]>y[0])&(exterior_points[:,1]<y[-1]))
    if len(candidate):
        p=exterior_points[candidate]
        above=p[:,2]>terrain(p[:,[1,0]])+0.1
        candidate=candidate[above];p=exterior_points[candidate]
        binxy=np.minimum(((p[:,:2]-[x[0],y[0]])/spacing).astype(int),grid_shape-1)
        cell=binxy[:,1]*grid_shape[0]+binxy[:,0]
        highest=np.full(grid_size,-np.inf);np.maximum.at(highest,cell,p[:,2])
        winners=np.full(grid_size,len(exterior_points),dtype=np.int64)
        top=np.flatnonzero(p[:,2]==highest[cell]);np.minimum.at(winners,cell[top],candidate[top])
        anchors=exterior_points[winners[winners<len(exterior_points)]]
    else:
        anchors=np.empty((0,3),dtype=float)
    stats['nonbuilding_anchor_points']=len(anchors)
    stats['nonbuilding_anchor_spacing_m']=spacing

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
    anchor_heights={}
    for ax,ay,az in anchors:
        index=vertex((ax,ay))
        anchor_heights[index]=max(anchor_heights.get(index,-np.inf),float(az))
    retry_history=[]
    for refinement_pass in range(8):
        # A ground triangle can be surrounded by building-edge vertices. Add an
        # interior node so nearby LiDAR can constrain it without moving the walls.
        for attempt in range(4):
            result=triangle.triangulate({'vertices':np.asarray(coords),'segments':np.asarray(segments,dtype=np.int32)},'pQ')
            if 'triangles' not in result: raise ValueError('Constrained footprint triangulation failed')
            xy=result['vertices']+origin_xy; tri=result['triangles'].astype(np.int64)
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
            protected=np.zeros(len(xy),dtype=bool)
            if supported: protected[np.unique(tri[labels>=0])]=True
            surrounded=(labels<0)&np.all(protected[tri],axis=1)
            if not np.any(surrounded):break
            if attempt==3:raise ValueError('Could not separate terrain from footprint boundaries')
            for center in xy[tri[surrounded]].mean(axis=1):vertex(center)
        base_z=terrain(xy[:,[1,0]])
        for index,height in anchor_heights.items():
            if not np.allclose(xy[index],np.asarray(coords[index])+origin_xy,rtol=0,atol=1e-6):
                raise ValueError('Triangulator reordered LiDAR feature anchors')
            base_z[index]=max(base_z[index],height)
        # Enforce non-noise returns against constrained triangles. Distribute each
        # deficit over non-footprint nodes; footprint and roof edges remain fixed.
        # Work at the exact XY precision used by the binary STL writer.
        xy_exported=(xy-origin_xy).astype(np.float32).astype(np.float64)+origin_xy
        tri_tree=STRtree(shapely.polygons(xy_exported[tri]))
        lifts=np.zeros(len(xy),dtype=float)
        # Keep footprint and roof nodes fixed so that retaining an adjacent return
        # does not erase the vertical building-ground interface.
        protected=np.zeros(len(xy),dtype=bool)
        if supported: protected[np.unique(tri[labels>=0])]=True
        # Test every non-noise return against the actual rounded geometry, even
        # inside footprints, because a rounded wall can move across a return.
        worst=0.0
        retry_points=[]
        lift_limit=2.0 if refinement_pass<3 else 6.0
        for start in range(0,len(relevant),250_000):
            chunk=relevant[start:start+250_000]
            hits=tri_tree.query(shapely.points(chunk[:,0],chunk[:,1]),predicate='intersects')
            if hits.size==0: continue
            point_ids, face_ids=hits
            # At sub-millimetre footprint seams STL rounding can move an
            # originally exterior return onto a roof triangle. Preserve it
            # against the actual exported geometry, not the unrounded polygon.
            roof_hit=labels[face_ids]>=0
            if np.any(roof_hit):
                rp=point_ids[roof_hit];rf=labels[face_ids[roof_hit]]
                chunk_groups=relevant_groups[start:start+len(chunk)]
                current=np.array([supported[i]['roof_z'] for i in rf])
                conflict=(chunk[rp,2]>current+1e-7)&~np.isin(chunk_groups[rp],(0,5))
                if np.any(conflict):raise ValueError('A classified non-building return conflicts with an STL-rounded building boundary')
                for i in np.unique(rf):
                    height=float(np.max(chunk[rp[rf==i],2]))
                    if height>supported[i]['roof_z']:
                        supported[i]['roof_z']=height
                        stats['boundary_roof_reconciliations']=stats.get('boundary_roof_reconciliations',0)+1
                covered=np.zeros(len(chunk),dtype=bool);covered[rp]=True
                keep=~covered[point_ids]
                point_ids,face_ids=point_ids[keep],face_ids[keep]
                if not len(point_ids):continue
            nodes=tri[face_ids]; verts=xy_exported[nodes]; pxy=chunk[point_ids,:2]
            det=(verts[:,1,1]-verts[:,2,1])*(verts[:,0,0]-verts[:,2,0])+(verts[:,2,0]-verts[:,1,0])*(verts[:,0,1]-verts[:,2,1])
            a=((verts[:,1,1]-verts[:,2,1])*(pxy[:,0]-verts[:,2,0])+(verts[:,2,0]-verts[:,1,0])*(pxy[:,1]-verts[:,2,1]))/det
            b=((verts[:,2,1]-verts[:,0,1])*(pxy[:,0]-verts[:,2,0])+(verts[:,0,0]-verts[:,2,0])*(pxy[:,1]-verts[:,2,1]))/det
            predicted=a*base_z[nodes[:,0]]+b*base_z[nodes[:,1]]+(1-a-b)*base_z[nodes[:,2]]
            deficit=np.maximum(chunk[point_ids,2]-predicted,0)
            worst=max(worst,float(deficit.max(initial=0)))
            weights=np.column_stack((a,b,1-a-b))
            free=~protected[nodes]
            available=(np.maximum(weights,0)*free).sum(axis=1)
            blocked=(deficit>1e-7)&(available<1e-8)
            required=np.divide(deficit,available,out=np.zeros_like(deficit),where=available>=1e-8)
            # Most returns are handled with small local lifts. Closely spaced
            # anchors can move by an STL float32 quantum after export; allow a
            # modestly larger lift after refinement to resolve those seams.
            retry=blocked | (required>lift_limit)
            if np.any(retry):retry_points.append(chunk[point_ids[retry]])
            for column in range(3):
                ok=free[:,column]&(required>0)&~retry
                np.maximum.at(lifts,nodes[ok,column],required[ok])
        if retry_points:
            additions=np.vstack(retry_points)
            for ax,ay,az in additions:
                idx=vertex((ax,ay))
                anchor_heights[idx]=max(anchor_heights.get(idx,-np.inf),float(az))
        else:
            base_z+=lifts
        if not retry_points:
            break
        retry_history.append(len(additions))
    else:
        raise ValueError(f'Could not retain LiDAR returns after adaptive refinement; retry counts {retry_history}')
    stats['buildings']=[{'id':f['id'],'source':f['source'],'roof_z_m':f['roof_z'],'roof_returns':f['roof_returns'],'support_bbox_fraction':f['support_bbox_fraction']} for f in supported]
    stats['adaptive_feature_refinement_passes']=refinement_pass
    stats['adaptive_retry_counts']=retry_history
    stats['total_feature_anchor_points']=len(anchor_heights)
    stats['final_pass_lift_limit_m']=lift_limit
    stats['max_lidar_deficit_before_correction_m']=worst
    stats['surface_vertices_raised']=int(np.count_nonzero(lifts))
    stats['maximum_surface_vertex_lift_m']=float(lifts.max(initial=0))
    conflicts=[]
    for i,building in enumerate(supported):
        used=np.unique(tri[labels==i])
        if len(used) and base_z[used].max() >= building['roof_z']-0.05:
            conflicts.append(building['id'])
    if conflicts:
        raise ValueError(f'{len(conflicts)} building roofs conflict with nearby LiDAR returns; increase resolution or inspect the footprints')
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
    # These counts describe the generated mesh, not new LiDAR classifications.
    stats['surface_geometry']={
        'building_roof_triangles':int(np.count_nonzero(labels>=0)),
        'building_wall_triangles':len(faces)-len(tri),
        'terrain_and_other_feature_triangles':int(np.count_nonzero(labels<0)),
    }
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
