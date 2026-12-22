"""LiDAR-supported bridge components; terrain and buildings remain separate.

Only classified bridge decks activate this path.  Dimensions of hidden faces
(deck thickness and cable radius) are explicit modeling parameters, not survey
measurements. All coordinates passed to the Boolean kernel are local float64.
"""
from dataclasses import dataclass
import numpy as np
import shapely
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label, gaussian_filter1d
from scipy.spatial import cKDTree
import logging

LOG=logging.getLogger(__name__)


@dataclass
class BridgeOptions:
    enabled: bool = True
    deck_thickness: float = 1.0
    cable_radius: float = .20

    def validate(self):
        if not isinstance(self.enabled,bool):raise ValueError('Bridge enabled must be boolean')
        if not np.isfinite(self.deck_thickness) or not 0 < self.deck_thickness <= 10:
            raise ValueError('Bridge deck thickness must be finite, >0 and <=10 m')
        if not np.isfinite(self.cable_radius) or not .02 <= self.cable_radius <= 1:
            raise ValueError('Cable radius must be finite and between .02 and 1 m')


def _mesh(vertices, faces):
    import manifold3d as m
    out=m.Manifold(m.Mesh64(np.asarray(vertices,dtype=float),np.asarray(faces,dtype=np.uint64)))
    if out.status()!=m.Error.NoError or out.is_empty() or out.volume()<=0:raise ValueError(f'Invalid bridge solid: {out.status()}')
    return out


def slab(xy,z,triangles,thickness):
    """Closed upward deck with a documented assumed lower offset."""
    n=len(xy);v=np.r_[np.c_[xy,z],np.c_[xy,z-thickness]]
    faces=list(triangles)+[face[::-1]+n for face in triangles]
    edges={}
    for face in triangles:
        for a,b in zip(face,np.roll(face,-1)):
            key=tuple(sorted((int(a),int(b))))
            if key in edges:edges.pop(key)
            else:edges[key]=(int(a),int(b))
    for a,b in edges.values():faces.extend([[b,a,a+n],[b,a+n,b+n]])
    return _mesh(v,faces)


def tube(a,b,radius,sides=8):
    """Closed independent cable segment, without triangles to adjacent stays."""
    d=np.asarray(b)-a;length=np.linalg.norm(d)
    if length<=0:raise ValueError('Zero-length bridge member')
    d/=length;basis=np.eye(3)[np.argmin(np.abs(d))]
    u=np.cross(d,basis);u/=np.linalg.norm(u);w=np.cross(d,u)
    angle=np.arange(sides)*2*np.pi/sides
    ring=radius*(np.cos(angle)[:,None]*u+np.sin(angle)[:,None]*w)
    v=np.r_[a+ring,b+ring,[a,b]];faces=[]
    for i in range(sides):
        j=(i+1)%sides
        faces.extend([[i,j,j+sides],[i,j+sides,i+sides],
                      [2*sides,j,i],[2*sides+1,i+sides,j+sides]])
    return _mesh(v,faces)


def _clusters(xy,spacing,minimum=1):
    lo=xy.min(0);bins=np.floor((xy-lo)/spacing).astype(int);size=bins.max(0)+1
    if np.prod(size)>4_000_000:raise ValueError('Bridge component extent too large; crop the scan')
    coords=tuple(bins.T[::-1]);grid=np.zeros(size[::-1],np.int32);np.add.at(grid,coords,1)
    regions,n=label(grid>=minimum,structure=np.ones((3,)*xy.shape[1]))
    return regions[coords],n


def _cable_lines(points,deck_height,tower_centers):
    """Seed from local linearity, robustly fit distinct 3D lines, retain gaps."""
    if len(points)<30 or not len(tower_centers):return []
    # Deterministic spatial thinning bounds fit cost on dense surveys.
    _,ids=np.unique(np.floor(points/.22).astype(np.int64),axis=0,return_index=True)
    q=points[np.sort(ids)]
    dist,nn=cKDTree(q).query(q,k=min(10,len(q)))
    centered=q[nn]-q[nn].mean(1)[:,None,:]
    values,vectors=np.linalg.eigh(np.einsum('nki,nkj->nij',centered,centered))
    direction=vectors[:,:,2]
    eligible=((values[:,2]-values[:,1])/np.maximum(values[:,2],1e-9)>.92)&(np.abs(direction[:,2])>.08)&(np.abs(direction[:,2])<.985)
    seeds=np.flatnonzero(eligible)
    rng=np.random.default_rng(42)
    if len(seeds)>2400:seeds=rng.choice(seeds,2400,replace=False)
    score_points=q[::max(1,len(q)//6000)]
    scored=[]
    for i in seeds:
        offset=score_points-q[i];t=offset@direction[i]
        residual=np.maximum(np.einsum('ij,ij->i',offset,offset)-t*t,0)
        hit=residual<.5**2
        if hit.sum()>=12 and np.ptp(t[hit])>15:scored.append((int(hit.sum()),int(i)))
    covered=np.zeros(len(q),bool);lines=[]
    for _,i in sorted(scored,reverse=True):
        if covered[i]:continue
        center=q[i];axis=direction[i]
        for _ in range(4):
            offset=q-center;t=offset@axis
            error=np.linalg.norm(np.cross(offset,axis),axis=1)
            inside=(error<.5)&~covered
            if inside.sum()<20:break
            r=q[inside];center=r.mean(0);_,_,v=np.linalg.svd(r-center,full_matrices=False);axis=v[0]
        if inside.sum()<20:continue
        if axis[2]<0:axis=-axis
        r=q[inside];projection=(r-center)@axis
        if np.ptp(projection)<18 or not .08<axis[2]<.985:continue
        # A cable must approach one measured pylon, not a neighboring structure.
        tops=[]
        for tower in tower_centers:
            ttop=np.dot(tower[:2]-center[:2],axis[:2])/max(np.dot(axis[:2],axis[:2]),1e-9)
            at=center+axis*ttop
            if np.linalg.norm(at[:2]-tower[:2])<5 and deck_height(at[None,:2])[0]+10<at[2]<tower[2]+2:
                tops.append(ttop)
        if not tops:continue
        upper=max(tops)
        # Extrapolate to the measured deck surface; cap at the pylon junction.
        bottom=float(projection.min())
        for _ in range(3):
            at=center+axis*bottom
            bottom+=(deck_height(at[None,:2])[0]-.25-at[2])/axis[2]
        if upper<=bottom or upper-projection.max()>30 or projection.min()-bottom>30:continue
        a=center+axis*bottom;b=center+axis*upper
        # Never merge neighboring parallel cable directions or distant pieces.
        duplicate=any(np.linalg.norm(np.cross(a-x, (y-x)/np.linalg.norm(y-x)))<.65 and
                      abs(np.dot(axis,(y-x)/np.linalg.norm(y-x)))>.999 for x,y in lines)
        if not duplicate:lines.append((a,b))
        all_error=np.linalg.norm(np.cross(q-center,axis),axis=1)
        covered|=(all_error<.65)&(((q-center)@axis)>=bottom)&(((q-center)@axis)<=upper)
        if len(lines)>=160:break
    return lines


def reconstruct(points,groups,footprints,options):
    """Return accepted components and masks; no bridge evidence is a no-op."""
    options.validate()
    deck_ids=np.flatnonzero(groups==3)
    if not options.enabled or len(deck_ids)<100:return None
    origin=points[groups!=6].min(0);p=points-origin
    labels,count=_clusters(p[deck_ids],5.)
    # Buildings and other footprint structures cannot supply bridge candidates.
    protected=np.zeros(len(p),bool)
    for f in footprints:
        protected|=shapely.intersects_xy(f['geometry'].buffer(2),points[:,0],points[:,1])
    objects=[];removed=np.zeros(len(p),bool);regions=[];records=[]
    for label_id in range(1,count+1):
        ids=deck_ids[labels==label_id]
        if len(ids)<100:continue
        deck=p[ids];center=deck[:,:2].mean(0)
        vals,vec=np.linalg.eigh(np.cov(deck[:,:2].T));along=vec[:,-1]
        if vals[-1]<25 or vals[-1]/max(vals[0],1)<3:continue
        if along[0]<0:along=-along
        across=np.array([-along[1],along[0]]);rot=np.c_[along,across]
        local=(p[:,:2]-center)@rot;d=local[ids]
        s0,s1=d[:,0].min(),d[:,0].max()
        stations=np.linspace(s0,s1,max(3,int(np.ceil((s1-s0)/3))+1))
        tlo=[];thi=[]
        for s in stations:
            near=np.abs(d[:,0]-s)<4
            if near.sum()<4:
                nearest=np.argsort(np.abs(d[:,0]-s))[:min(20,len(d))];tt=d[nearest,1]
            else:tt=d[near,1]
            tlo.append(float(np.quantile(tt,.002))-.1);thi.append(float(np.quantile(tt,.998))+.1)
        tlo=gaussian_filter1d(tlo,1);thi=gaussian_filter1d(thi,1)
        nt=max(3,int(np.ceil(max(thi-tlo)/2))+1);frac=np.linspace(0,1,nt)
        ss=np.repeat(stations,nt);tt=(tlo[:,None]+(thi-tlo)[:,None]*frac).ravel()
        xy=np.c_[ss,tt]@rot.T+center
        dtree=cKDTree(deck[:,:2])
        def height(xy):
            _,nn=dtree.query(xy,k=min(12,len(deck)))
            return np.median(deck[nn,2],axis=1)
        z=height(xy).reshape(-1,nt)
        z=gaussian_filter1d(z,.7,axis=0).ravel()
        LOG.info('Deck: %d returns, %d stations',len(ids),len(stations))
        faces=[]
        for j in range(len(stations)-1):
            for k in range(nt-1):
                a=j*nt+k;b=a+nt;faces.extend([[a,b+1,a+1],[a,b,b+1]])
        # Frame [along,across] has positive determinant.
        objects.append(slab(xy,z,np.asarray(faces),options.deck_thickness))
        outline=shapely.Polygon(np.r_[xy[::nt],xy[nt-1::nt][::-1]])
        # The deck class can omit cycleways, girders and parapets just outside
        # its measured edge. Include that local fringe in 3D reconstruction so
        # its returns cannot leave an elevated curtain in the terrain layer.
        corridor=outline.buffer(12)
        in_corridor=shapely.intersects_xy(corridor,p[:,0],p[:,1])&~protected
        # Use the longitudinal profile for broad membership queries; reserve
        # nearest measured deck neighborhoods for the actual surface fit.
        reference=np.interp(local[:,0],stations,np.median(z.reshape(-1,nt),axis=1))
        near_deck=in_corridor&(groups==0)&(p[:,2]>reference-2)&(p[:,2]<reference+3)
        selected=(groups==3)|near_deck
        # Find narrow pylon tops above the cable attachment level.
        candidates=in_corridor&(groups==0)&(p[:,2]>reference+3)
        high=p[candidates];towers=[];tower_solids=[]
        if len(high)>=30:
            cutoff=np.quantile(high[:,2],.999)-8
            tops=high[high[:,2]>cutoff]
            if len(tops)>=5:
                tl,tn=_clusters(tops[:,:2],2.)
                for k in range(1,tn+1):
                    top=tops[tl==k]
                    if len(top)<5 or np.max(np.ptp(top[:,:2],axis=0))>20:continue
                    mid=np.median(top[:,:2],axis=0);h=float(top[:,2].max())
                    upper=in_corridor&(groups==0)&(np.linalg.norm(p[:,:2]-mid,axis=1)<6)
                    if upper.sum()<20:continue
                    bounds=np.quantile((top[:,:2]-center)@rot,[.01,.99],axis=0)
                    widths=np.clip(bounds[1]-bounds[0]+.2,1.,10.)
                    middle=bounds.mean(0);corners=middle+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*widths*.5
                    corners=corners@rot.T+center
                    # Ground is independently measured, not the draped bridge.
                    ground=p[(groups==1)]
                    _,gi=cKDTree(ground[:,:2]).query(mid,k=min(12,len(ground)))
                    base=float(np.median(ground[gi,2]))-.1
                    tower_solids.append(slab(corners,np.full(4,h),np.array([[0,1,2],[0,2,3]]),h-base))
                    towers.append(np.r_[mid,h])
                    inside=shapely.intersects_xy(shapely.Polygon(corners).buffer(.7),p[:,0],p[:,1])
                    selected|=inside&(groups==0)&(p[:,2]>base)&~protected
        objects.extend(tower_solids)
        cable_points=p[candidates&~selected]
        LOG.info('Pylons: %d; candidate cable returns: %d',len(towers),len(cable_points))
        lines=_cable_lines(cable_points,height,towers)
        LOG.info('Cable lines: %d',len(lines))
        for a,b in lines:
            objects.append(tube(a,b,options.cable_radius))
            axis=(b-a)/np.linalg.norm(b-a);t=(p-a)@axis
            match=(t>=-.5)&(t<=np.linalg.norm(b-a)+.5)&(np.linalg.norm(np.cross(p-a,axis),axis=1)<.9)
            selected|=match&in_corridor&(groups==0)
        # Remaining measured bridge detail stays three-dimensional too. Small
        # occupied cells preserve unmatched stay fragments/fixtures without
        # reconnecting them via the XY terrain height field.
        residual=candidates&~selected
        residual_count=int(residual.sum());residual_cells=0
        if residual.any():
            import manifold3d as m
            bins=np.floor(p[residual]/.75).astype(np.int64)
            bins=np.unique(bins,axis=0);residual_cells=len(bins)
            for cell in bins:
                objects.append(m.Manifold.cube([.77,.77,.77]).translate(cell*.75-.01))
            selected|=residual
        # Repeated vertical returns below the deck support narrow approach
        # piers. Their missing top connections are explicitly inferred.
        pier_count=0
        below=in_corridor&(groups==0)&(p[:,2]<reference-2)&(p[:,2]>10)
        if below.sum()>=12:
            bp=p[below];bins=np.floor(bp[:,:2]).astype(int);lo=bins.min(0);bins-=lo;size=bins.max(0)+1
            ids2=bins[:,1]*size[0]+bins[:,0];counts=np.bincount(ids2,minlength=int(np.prod(size)))
            mn=np.full(len(counts),np.inf);mx=np.full(len(counts),-np.inf)
            np.minimum.at(mn,ids2,bp[:,2]);np.maximum.at(mx,ids2,bp[:,2])
            mask=(counts>=8)&(mx-mn>8)
            lab,number=label(mask.reshape(size[::-1]),np.ones((3,3)))
            for k in range(1,number+1):
                rows,cols=np.where(lab==k)
                if not len(rows):continue
                xylo=lo+[cols.min(),rows.min()];xyhi=lo+[cols.max()+1,rows.max()+1]
                if max(xyhi-xylo)>12:continue
                middle=(xylo+xyhi)/2
                if any(np.linalg.norm(middle-t[:2])<8 for t in towers):continue
                local_ids=(p[:,0]>=xylo[0]-.3)&(p[:,0]<=xyhi[0]+.3)&(p[:,1]>=xylo[1]-.3)&(p[:,1]<=xyhi[1]+.3)
                ground_ids=np.flatnonzero((groups==1)&local_ids)
                base=float(np.median(p[ground_ids,2]))-.1 if len(ground_ids) else float(bp[lab[bins[:,1],bins[:,0]]==k,2].min())
                top=float(height(middle[None,:])[0])+.05
                corners=np.array([xylo,[xyhi[0],xylo[1]],xyhi,[xylo[0],xyhi[1]]])
                objects.append(slab(corners,np.full(4,top),np.array([[0,1,2],[0,2,3]]),top-base))
                selected|=local_ids&in_corridor&(groups==0)&(p[:,2]>=base)&(p[:,2]<=top)
                pier_count+=1
        lower_ids=np.flatnonzero(in_corridor&(groups==0)&~selected)
        lower_detail_count=0
        if len(lower_ids):
            ground=p[groups==1]
            _,nearest=cKDTree(ground[:,:2]).query(p[lower_ids,:2])
            lower_ids=lower_ids[p[lower_ids,2]>ground[nearest,2]+2.5]
            if len(lower_ids):
                import manifold3d as m
                cells=np.unique(np.floor(p[lower_ids]/.75).astype(np.int64),axis=0)
                for cell in cells:objects.append(m.Manifold.cube([.77,.77,.77]).translate(cell*.75-.01))
                selected[lower_ids]=True;lower_detail_count=len(lower_ids);residual_cells+=len(cells)
        removed|=selected&in_corridor
        regions.append(corridor)
        records.append({'deck_returns':len(ids),'tower_count':len(towers),'pier_count':pier_count,'cable_count':len(lines),
                        'residual_detail_returns':residual_count,'residual_detail_cells':residual_cells,'residual_cell_size_m':.75,
                        'lower_detail_returns':lower_detail_count,
                        'unmodeled_elevated_returns':0,
                        'deck_thickness_m_assumed':options.deck_thickness,'cable_radius_m_assumed':options.cable_radius,
                        'tower_bases':'classified ground; hidden side faces inferred',
                        'cable_endpoints_local':[[a.tolist(),b.tolist()] for a,b in lines],
                        'tower_tops_local':[t.tolist() for t in towers]})
    if not objects:return None
    return {'origin':origin,'solids':objects,'excluded':removed,'protected':protected,
            'regions':regions,'records':records}


def apply_components(vertices,faces,perimeter,grid,points,groups,buildings,model,tightness=.85):
    """Lower only bridge terrain; leave every supported building vertex intact."""
    from lidar_roof_surface import clean_field
    from scipy.interpolate import NearestNDInterpolator
    x,y,_=grid;n=len(x);low=np.array([x[0],y[0]]);span=[np.ptp(x),np.ptp(y)]
    keep=(groups!=6)&~model['excluded'];p=points[keep]
    bins=np.clip(np.rint((p[:,:2]-low)/span*(n-1)).astype(int),0,n-1)
    top=np.full((n,n),-np.inf);np.maximum.at(top,(bins[:,1],bins[:,0]),p[:,2])
    yy,xx=np.meshgrid(y,x,indexing='ij');query=np.c_[xx.ravel(),yy.ravel()];finite=np.isfinite(top)
    if not finite.all():top[~finite]=NearestNDInterpolator(query[finite.ravel()],top[finite])(query[~finite.ravel()])
    top,_=clean_field(top,1.8-1.2*tightness)
    field=RegularGridInterpolator((y,x),top,bounds_error=False,fill_value=None)
    region=shapely.union_all(model['regions']).buffer(12)
    mask=shapely.intersects_xy(region,vertices[:,0]-model['origin'][0],vertices[:,1]-model['origin'][1])
    for building in buildings:
        geom=shapely.from_geojson(__import__('json').dumps(building['fitted_outline_xy'])).buffer(2)
        mask&=~shapely.intersects_xy(geom,vertices[:,0],vertices[:,1])
    adjusted=vertices.copy();adjusted[mask,2]=field(adjusted[mask][:,[1,0]])
    return adjusted,{'terrain_vertices_adjusted':int(mask.sum()),'building_vertices_changed':0,
                     'bridges':model['records'],'component_origin':model['origin'].tolist()}


def combine_surface(vertices,faces,perimeter,model):
    """Union bridge solids with the terrain solid, then remove its floor/sides."""
    import manifold3d as m
    origin=model['origin'];v=vertices-origin;floor=float(v[:,2].min()-2)
    edge=v[perimeter];bottom=edge.copy();bottom[:,2]=floor
    nv=len(v);vv=np.r_[v,bottom,[[*edge[:,:2].mean(0),floor]]];ff=list(faces)
    for i in range(len(edge)):
        j=(i+1)%len(edge);a=int(perimeter[i]);b=int(perimeter[j]);c=nv+i;d=nv+j
        ff.extend([[b,a,c],[b,c,d],[nv+len(edge),d,c]])
    terrain=_mesh(vv,ff)
    combined=m.Manifold.batch_boolean([terrain,*model['solids']],m.OpType.Add)
    lo=v[:,:2].min(0);hi=v[:,:2].max(0);highest=combined.bounding_box()[5]
    clip=m.Manifold.cube([*(hi-lo),highest-floor+1]).translate([*lo,floor])
    combined=(combined^clip).simplify(.001)
    if combined.status()!=m.Error.NoError:raise ValueError(f'Bridge union failed: {combined.status()}')
    mesh=combined.to_mesh64();verts=np.asarray(mesh.vert_properties)[:,:3];tri=np.asarray(mesh.tri_verts,dtype=np.int64)
    coords=verts[tri];tol=1e-6
    artificial=np.all(np.abs(coords[:,:,2]-floor)<tol,axis=1)
    for axis in (0,1):
        artificial|=np.all(np.abs(coords[:,:,axis]-lo[axis])<tol,axis=1)|np.all(np.abs(coords[:,:,axis]-hi[axis])<tol,axis=1)
    # Keep the closed solid too: the volume exporter subtracts it from its box,
    # so internal bridge undersides face the connected air volume correctly.
    tri=tri[~artificial]
    used,inverse=np.unique(tri,return_inverse=True)
    return verts[used]+origin,inverse.reshape(-1,3),combined, floor


def component_volume(path,output_dir,*,height=None,clearance=None):
    """Domain minus assembled solids: keeps the passage below an elevated deck."""
    import json,struct
    from pathlib import Path
    import manifold3d as m
    from lidar_surface import write_stl_facets
    path=Path(path);output_dir=Path(output_dir)
    with np.load(path,allow_pickle=False) as a:
        vertices=a['solid_vertices'];faces=a['solid_faces'];surface=a['vertices']
        x=a['x'];y=a['y'];floor=float(a['solid_floor'])
    origin=np.array([x[0],y[0],surface[:,2].min()])
    maximum=float(surface[:,2].max());lid=origin[2]+height if height is not None else maximum+clearance
    if lid<=maximum:raise ValueError('Lid must be above every component')
    solid=_mesh(vertices-origin,faces)
    box=m.Manifold.cube([np.ptp(x),np.ptp(y),lid-floor]).translate([0,0,floor-origin[2]])
    air=(box-solid).simplify(.001)
    if air.status()!=m.Error.NoError or air.is_empty():raise ValueError(f'Air-volume subtraction failed: {air.status()}')
    mesh=air.to_mesh64();v=np.asarray(mesh.vert_properties)[:,:3];f=np.asarray(mesh.tri_verts)
    rounded=v[f].astype(np.float32)
    normal=np.cross(rounded[:,1].astype(float)-rounded[:,0],rounded[:,2].astype(float)-rounded[:,0])
    keep=np.linalg.norm(normal,axis=1)>0
    dropped=int((~keep).sum());rounded=rounded[keep]
    from lidar_mesh_volume import validate_facets,conform_stl_facets
    rounded=conform_stl_facets(rounded)
    validate_facets(rounded)
    result={'schema_version':3,'input':path.name,'units':{'x':'m','y':'m','z':'m','volume':'m^3'},
            'mesh_origin':origin.tolist(),'height_specification':{'mode':'height' if height is not None else 'clearance','value_m':height if height is not None else clearance},
            'top_elevation_m':lid,'clearance_m':lid-maximum,'triangle_count':len(rounded),
            'collapsed_zero_area_facets_removed':dropped,
            'volume_m3':float(air.volume()),'watertight_edges':True,
            'method':'bounding domain minus union of terrain, buildings and bridge solids'}
    output_dir.mkdir(parents=True,exist_ok=True)
    with (output_dir/'volume.stl').open('wb') as stream:
        stream.write(b'Topo Shrinko component air volume; local XYZ metres'.ljust(80,b' '))
        stream.write(struct.pack('<I',len(rounded)));write_stl_facets(stream,rounded)
    (output_dir/'volume_metadata.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
