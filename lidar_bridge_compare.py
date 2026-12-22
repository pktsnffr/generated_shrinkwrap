"""Render and validate component bridges against a saved legacy run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from lidar_surface import STL_TRIANGLE
from lidar_validation import TriangleDistance


def facets(root):
    meta=json.loads((root/'surface/surface_metadata.json').read_text())
    records=np.memmap(root/'surface/surface.stl',dtype=STL_TRIANGLE,mode='r',offset=84,shape=(meta['triangle_count'],))
    return np.asarray(records['vertices'],dtype=float)+meta['mesh_origin'],meta


def compare(before,after,output):
    before,after,output=map(Path,(before,after,output));output.mkdir(parents=True,exist_ok=True)
    with np.load(after/'preprocessed/points.npz') as a:p=a['points'];g=a['classification_group'];codes=a['classification']
    with np.load(before/'preprocessed/points.npz') as a:
        if not np.array_equal(p,a['points']) or not np.array_equal(codes,a['classification']):
            raise ValueError('Comparison must use identical source points and order')
    old,old_meta=facets(before);new,new_meta=facets(after)
    origin=p.min(0);deck=p[g==3];mean=deck[:,:2].mean(0)
    _,axes=np.linalg.eigh(np.cov(deck[:,:2].T));u=axes[:,-1]*np.sign(axes[0,-1]);w=np.array([-u[1],u[0]]);rotation=np.c_[u,w]
    def transform(q):
        r=q.copy();r[...,:2]=(q[...,:2]-mean)@rotation;return r
    cloud=transform(p);old_local=transform(old);new_local=transform(new)
    low=cloud[g!=6].min(0);high=cloud[g!=6].max(0);norm=Normalize(low[2],high[2])
    rng=np.random.default_rng(42);ids=rng.choice(np.flatnonzero(g!=6),100000,replace=False)
    ids=np.unique(np.r_[ids,np.flatnonzero((g!=6)&(p[:,2]>75))[::2]])
    def setup(ax):
        ax.set_proj_type('ortho');ax.view_init(elev=18,azim=-83);ax.set_axis_off()
        ax.set_xlim(low[0],high[0]);ax.set_ylim(low[1],high[1]);ax.set_zlim(low[2],high[2]);ax.set_box_aspect(high-low,zoom=1.5)
    def mesh(ax,tri):
        n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);light=np.array([.3,-.5,.8]);light/=np.linalg.norm(light)
        brightness=.65+.35*np.maximum(n@light/np.linalg.norm(n,axis=1),0)
        colors=np.c_[np.array([.72,.75,.78])*brightness[:,None],np.ones(len(tri))]
        ax.add_collection3d(Poly3DCollection(tri,facecolors=colors,edgecolors='none',antialiaseds=False))
        dots=np.unique(tri.reshape(-1,3),axis=0)
        ax.scatter(*dots.T,c=dots[:,2],cmap='viridis',norm=norm,s=.35,depthshade=False,linewidths=0);setup(ax)
    fig=Figure(figsize=(21,6),layout='constrained');FigureCanvasAgg(fig)
    ax=fig.add_subplot(131,projection='3d');setup(ax)
    ax.scatter(*cloud[ids].T,c=cloud[ids,2],cmap='viridis',norm=norm,s=.3,depthshade=False,linewidths=0)
    ax.set_title('Source LiDAR',fontsize=16)
    for i,tri,title in [(2,old_local,'Before: single upper surface'),(3,new_local,'After: separate bridge components')]:
        ax=fig.add_subplot(1,3,i,projection='3d');mesh(ax,tri);ax.set_title(title,fontsize=16)
    fig.suptitle('Identical camera and height scale · gray STL faces, height-colored vertices',fontsize=16)
    fig.savefig(output/'comparison.png',dpi=150)
    fig=Figure(figsize=(15,6),layout='constrained');FigureCanvasAgg(fig)
    ax=fig.add_subplot(111,projection='3d');mesh(ax,new_local);ax.set_title('Component bridge surface · complete exported STL',fontsize=16)
    fig.savefig(output/'bridge-3d.png',dpi=150)

    trees=[TriangleDistance(root/'surface/surface.stl',root/'surface/surface_metadata.json') for root in (before,after)]
    result={'samples_per_cohort':512,'seed':42,'distance_units':'EPSG:3857 XY with assumed metre Z',
            'before_triangles':len(old),'after_triangles':len(new),'cohorts':{}}
    rng=np.random.default_rng(42)
    for name,mask in [('scene',g!=6),('bridge_deck',g==3),('water',g==2),('ground',g==1),('high_structure',(g!=6)&(p[:,2]>80))]:
        ids=np.flatnonzero(mask);ids=rng.choice(ids,min(512,len(ids)),replace=False)
        record={}
        for label,tree in zip(('before','after'),trees):
            d=tree.query(p[ids]);record[label]={'median_m':float(np.median(d)),'p95_m':float(np.quantile(d,.95)),'above_1m':int((d>1).sum())}
        result['cohorts'][name]=record

    # Preserve source footprint roofs in this bridge scene as well as the
    # separate full-building regression. Use top-height differences only here.
    roof=np.zeros(len(p),bool)
    for b in old_meta['footprint_guidance']['buildings']:
        geom=shapely.from_geojson(json.dumps(b['fitted_outline_xy'])).buffer(-.5)
        roof|=shapely.contains_xy(geom,p[:,0],p[:,1])
    differences=[]
    for root in (before,after):
        with np.load(root/'difference/point-differences.npz') as a:differences.append(a['signed_difference'])
    dz=np.abs(differences[0][roof]-differences[1][roof])
    result['bridge_scene_building_roofs']={'returns':int(roof.sum()),'maximum_top_height_change_m':float(dz.max()),
                                         'p95_top_height_change_m':float(np.quantile(dz,.95))}
    if dz.max()>.011:raise ValueError('Bridge processing changed a protected building roof by more than source precision')

    # Test the channel at three longitudinal positions between the two pylons.
    from lidar_bridge import _mesh
    with np.load(after/'surface/surface.npz') as a:
        solid=_mesh(a['solid_vertices']-origin,a['solid_faces'])
    tower=new_meta['bridge_components']['bridges'][0]['tower_tops_local']
    tower_origin=np.asarray(new_meta['bridge_components']['component_origin'])
    tower_s=sorted((np.asarray(tower)[:,:2]+tower_origin[:2]-mean)@u)
    rays=[]
    for fraction in (.35,.5,.65):
        s=tower_s[0]+fraction*(tower_s[-1]-tower_s[0])
        for z in (10.,20.,40.):
            a=np.r_[mean+u*s-w*65,z];b=np.r_[mean+u*s+w*65,z]
            hits=solid.ray_cast(a-origin,b-origin)
            rays.append({'longitudinal_fraction_between_pylons':fraction,'elevation_m':z,'surface_hits':len(hits)})
    result['under_bridge_crossing_rays']=rays
    if any(r['surface_hits'] for r in rays):raise ValueError('A tested under-bridge channel path is blocked')

    # A transverse slice at midspan shows the slab and lower boundary apart.
    mid=(tower_s[0]+tower_s[-1])/2
    fig=Figure(figsize=(14,5),layout='constrained');FigureCanvasAgg(fig);ax=fig.subplots()
    mask=np.abs(cloud[:,0]-mid)<2
    ax.scatter(cloud[mask,1],cloud[mask,2],c='#666666',s=1,label='Source returns within 2 m of section')
    for triangles,color,label in [(old_local,'#b16048','Before STL'),(new_local,'#2b8b85','Component STL')]:
        segments=[]
        for tri in triangles[(triangles[:,:,0].min(1)<=mid)&(triangles[:,:,0].max(1)>=mid)]:
            hit=[]
            for a,b in zip(tri,np.roll(tri,-1,axis=0)):
                if (a[0]<=mid<b[0]) or (b[0]<=mid<a[0]):
                    t=(mid-a[0])/(b[0]-a[0]);q=a+t*(b-a);hit.append(q[1:])
            if len(hit)==2:segments.append(hit)
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(segments,colors=color,linewidths=1.2,label=label))
    ax.set(xlim=(-80,80),ylim=(-6,85),xlabel='Across bridge (projected m)',ylabel='Elevation (assumed m)',title='Midspan section: water/ground, open passage, deck underside and deck top')
    ax.legend();ax.grid(alpha=.15);fig.savefig(output/'clearance-section.png',dpi=150)
    result['surface_sha256']=hashlib.sha256((after/'surface/surface.stl').read_bytes()).hexdigest()
    (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before');parser.add_argument('after');parser.add_argument('--output-dir',required=True)
    a=parser.parse_args();print(json.dumps(compare(a.before,a.after,a.output_dir),indent=2))


if __name__=='__main__':main()
