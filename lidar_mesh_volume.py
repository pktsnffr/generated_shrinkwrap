"""Close a footprint-constrained surface with a lid to form an air volume."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from lidar_surface import write_stl_facets


def generate_mesh_volume(path, output_dir, *, height=None, clearance=None):
    path=Path(path);output_dir=Path(output_dir)
    if (height is None)==(clearance is None):raise ValueError('Specify exactly one height or clearance')
    value=float(height if height is not None else clearance)
    if not np.isfinite(value) or value<=0:raise ValueError('Height or clearance must be a finite positive number')
    for name in ('volume.stl','volume_metadata.json'):
        if (output_dir/name).exists() or (output_dir/name).is_symlink():raise ValueError(f'Output already exists: {output_dir/name}')
    with np.load(path,allow_pickle=False) as a:
        v=np.asarray(a['vertices'],dtype=float);f=np.asarray(a['faces'],dtype=np.int64);p=np.asarray(a['perimeter'],dtype=np.int64)
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not len(f) or len(p)<3 or not np.isfinite(v).all() or np.any(f<0) or np.any(f>=len(v)) or np.any(p<0) or np.any(p>=len(v)):
        raise ValueError('Invalid footprint surface mesh')
    origin=np.array([v[:,0].min(),v[:,1].min(),v[:,2].min()]);loc=v-origin
    relief=float(loc[:,2].max());lid=float(value if height is not None else relief+value)
    if lid<=relief:raise ValueError('Lid must be above every surface point')
    # Construct downward-facing surface and outward-facing walls and lid.
    bottom=loc[f[:,[0,2,1]]];edge=loc[p];nxt=np.roll(edge,-1,axis=0)
    lid_edge=edge.copy();lid_edge[:,2]=lid;nxt_lid=np.roll(lid_edge,-1,axis=0)
    wall1=np.stack((edge,nxt,nxt_lid),axis=1);wall2=np.stack((edge,nxt_lid,lid_edge),axis=1)
    center=np.array([(loc[:,0].min()+loc[:,0].max())/2,(loc[:,1].min()+loc[:,1].max())/2,lid])
    roof=np.stack((np.broadcast_to(center,edge.shape),lid_edge,nxt_lid),axis=1)
    facets=np.concatenate((bottom,wall1,wall2,roof))
    # Every boundary edge must have exactly two incident, oppositely-oriented
    # faces after STL float32 conversion. This also checks triangulation seams.
    rounded=facets.astype(np.float32)
    _,inverse=np.unique(rounded.reshape(-1,3),axis=0,return_inverse=True)
    ids=inverse.reshape(-1,3);edges=np.concatenate((ids[:,[0,1]],ids[:,[1,2]],ids[:,[2,0]]))
    signs=np.where(edges[:,0]<edges[:,1],1,-1);edges.sort(axis=1)
    order=np.lexsort((edges[:,1],edges[:,0]));edges=edges[order];signs=signs[order]
    starts=np.r_[0,np.flatnonzero(np.any(edges[1:]!=edges[:-1],axis=1))+1]
    counts=np.diff(np.r_[starts,len(edges)])
    if np.any(counts!=2) or np.any(signs[starts]+signs[starts+1]!=0):raise ValueError('Volume mesh is not watertight with consistent winding')
    actual=rounded.astype(float)
    volume=float(np.einsum('ij,ij->i',actual[:,0],np.cross(actual[:,1],actual[:,2])).sum()/6)
    if volume<=0:raise ValueError('Volume mesh orientation is not outward')
    meta={'schema_version':2,'input':path.name,'units':{'x':'m','y':'m','z':'m','volume':'m^3'},'mesh_origin':origin.tolist(),'height_specification':{'mode':'height' if height is not None else 'clearance','value_m':value},'height_m':lid,'top_elevation_m':float(origin[2]+lid),'clearance_m':lid-relief,'surface_relief_m':relief,'volume_m3':volume,'stl_volume_m3':volume,'triangle_count':len(facets),'watertight_edges':True}
    output_dir.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        temp=Path(temp)
        with (temp/'volume.stl').open('wb') as stream:
            stream.write(b'Topo Shrinko footprint air volume; local XYZ metres'.ljust(80,b' '));stream.write(struct.pack('<I',len(facets)))
            for start in range(0,len(rounded),100_000):write_stl_facets(stream,rounded[start:start+100_000])
        (temp/'volume_metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
        for name in ('volume.stl','volume_metadata.json'):(temp/name).rename(output_dir/name)
    return meta
