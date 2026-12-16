"""Compare LiDAR elevations to the upper surface of the actual exported STL."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shapely
from shapely.strtree import STRtree
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from lidar_surface import STL_TRIANGLE


def read_surface(stl_path, metadata_path):
    meta=json.loads(Path(metadata_path).read_text())
    origin=np.asarray(meta['mesh_origin'],dtype=float)
    if origin.shape!=(3,) or not np.isfinite(origin).all():raise ValueError('Invalid STL origin')
    p=Path(stl_path)
    with p.open('rb') as f:
        header=f.read(84)
    if len(header)!=84:raise ValueError('Invalid binary STL')
    count=int.from_bytes(header[80:84],'little')
    if not count or p.stat().st_size != 84+50*count:raise ValueError('Invalid binary STL length')
    data=np.memmap(p,dtype=STL_TRIANGLE,mode='r',offset=84,shape=(count,))
    triangles=np.asarray(data['vertices'],dtype=np.float64)+origin
    xy=triangles[:,:,:2]
    area=(xy[:,1,0]-xy[:,0,0])*(xy[:,2,1]-xy[:,0,1])-(xy[:,1,1]-xy[:,0,1])*(xy[:,2,0]-xy[:,0,0])
    top=triangles[np.abs(area)>1e-10]
    if not len(top) or not np.isfinite(top).all():raise ValueError('STL has no usable nonvertical triangles')
    return top


def compare_points(points,triangles,batch=200_000):
    """Return point Z minus topmost STL Z at its XY; NaN outside the mesh."""
    tree=STRtree(shapely.polygons(triangles[:,:,:2]))
    out=np.full(len(points),np.nan,dtype=np.float64)
    for start in range(0,len(points),batch):
        chunk=points[start:start+batch]
        hits=tree.query(shapely.points(chunk[:,0],chunk[:,1]),predicate='intersects')
        if not hits.size:continue
        point_id,tri_id=hits;p=chunk[point_id,:2];v=triangles[tri_id]
        det=(v[:,1,1]-v[:,2,1])*(v[:,0,0]-v[:,2,0])+(v[:,2,0]-v[:,1,0])*(v[:,0,1]-v[:,2,1])
        a=((v[:,1,1]-v[:,2,1])*(p[:,0]-v[:,2,0])+(v[:,2,0]-v[:,1,0])*(p[:,1]-v[:,2,1]))/det
        b=((v[:,2,1]-v[:,0,1])*(p[:,0]-v[:,2,0])+(v[:,0,0]-v[:,2,0])*(p[:,1]-v[:,2,1]))/det
        z=a*v[:,0,2]+b*v[:,1,2]+(1-a-b)*v[:,2,2]
        upper=np.full(len(chunk),-np.inf);np.maximum.at(upper,point_id,z)
        valid=np.isfinite(upper);out[start:start+len(chunk)][valid]=chunk[valid,2]-upper[valid]
    return out


def difference_map(points_path,stl_path,surface_metadata,output_dir,*,grid_size=256):
    if not 8<=grid_size<=2048:raise ValueError('grid size must be 8–2048')
    out=Path(output_dir)
    names=('difference-map.png','difference-grid.npz','point-differences.npz','difference-metadata.json')
    for n in names:
        if (out/n).exists() or (out/n).is_symlink():raise ValueError(f'Output already exists: {out/n}')
    with np.load(points_path,allow_pickle=False) as a:
        points=np.asarray(a['points'],dtype=np.float64)
        groups=np.asarray(a['classification_group']) if 'classification_group' in a else np.zeros(len(points),dtype=np.uint8)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all() or groups.shape!=(len(points),):raise ValueError('Invalid input points')
    triangles=read_surface(stl_path,surface_metadata)
    residual=compare_points(points,triangles)
    valid=np.isfinite(residual);nonnoise=groups!=6
    considered=valid & nonnoise
    if not considered.any():raise ValueError('No non-noise LiDAR points overlap the STL')
    low=points[nonnoise,:2].min(axis=0);high=points[nonnoise,:2].max(axis=0)
    if np.any(high<=low):raise ValueError('Points must span an XY area')
    xy=np.floor((points[:,:2]-low)/(high-low)*grid_size).astype(int)
    xy=np.clip(xy,0,grid_size-1);ids=xy[:,1]*grid_size+xy[:,0]
    above=np.full(grid_size**2,-np.inf);below=np.full(grid_size**2,-np.inf);counts=np.zeros(grid_size**2,dtype=np.int64)
    np.maximum.at(above,ids[considered],np.maximum(residual[considered],0))
    np.maximum.at(below,ids[considered],np.maximum(-residual[considered],0))
    np.add.at(counts,ids[considered],1)
    above[~np.isfinite(above)]=np.nan;below[~np.isfinite(below)]=np.nan
    above=above.reshape(grid_size,grid_size);below=below.reshape(grid_size,grid_size);counts=counts.reshape(grid_size,grid_size)
    r=residual[considered]
    meta={'points_file':str(points_path),'stl_file':str(stl_path),'surface_metadata':str(surface_metadata),'point_count':len(points),
          'noise_excluded_from_map':int((~nonnoise).sum()),'non_noise_matched':int(considered.sum()),'non_noise_outside_stl_xy':int((nonnoise & ~valid).sum()),
          'signed_difference':'point Z minus highest STL surface Z at same XY','units':'metres as stored in preprocessed point data',
          'above_0_1m':int((r>0.1).sum()),'above_1m':int((r>1).sum()),'below_minus_1m':int((r < -1).sum()),
          'min_m':float(r.min()),'max_m':float(r.max()),'quantiles_m':{str(q):float(np.quantile(r,q)) for q in (0.01,0.5,0.95,0.99)},
          'note':'Vertical top-surface comparison, not 3D nearest distance. Below-surface returns can be ground under roofs or wall hits; unmeasured space is not evidence. STL XY rounding can leave boundary points unmatched. LiDAR Z units/datum must be validated.'}
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        t=Path(tmp);np.savez_compressed(t/'difference-grid.npz',above_max=above,below_max=below,count=counts,bounds=np.r_[low,high])
        np.savez_compressed(t/'point-differences.npz',signed_difference=residual,classification_group=groups)
        (t/'difference-metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
        fig=Figure(figsize=(14,6),layout='constrained');FigureCanvasAgg(fig);axes=fig.subplots(1,2)
        for ax,data,title,cmap in ((axes[0],above,'LiDAR above STL (potential missed features)','magma'),(axes[1],below,'STL above return (overwrap or occlusion)','viridis')):
            vmax=max(1.0,float(np.nanpercentile(data,99)))
            im=ax.imshow(data,origin='lower',extent=(0,high[0]-low[0],0,high[1]-low[1]),cmap=cmap,vmin=0,vmax=vmax,interpolation='nearest')
            ax.set(title=title,xlabel=f'X offset from {low[0]:.2f} (m)',ylabel=f'Y offset from {low[1]:.2f} (m)')
            fig.colorbar(im,ax=ax,label='Maximum vertical separation per cell (m)',extend='max')
        fig.suptitle('LiDAR return elevations versus exported STL top surface\nWhite: no matched returns; color scales clip at the 99th percentile',fontsize=13)
        fig.savefig(t/'difference-map.png',dpi=150)
        for n in names:(t/n).rename(out/n)
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('points');p.add_argument('stl');p.add_argument('surface_metadata');p.add_argument('--output-dir',required=True);p.add_argument('--grid-size',type=int,default=256)
    a=p.parse_args()
    try:r=difference_map(a.points,a.stl,a.surface_metadata,a.output_dir,grid_size=a.grid_size)
    except (ValueError,OSError,KeyError) as e:p.exit(1,f'Topo Shrinko difference: {e}\n')
    print(json.dumps(r,indent=2))

if __name__=='__main__':main()
