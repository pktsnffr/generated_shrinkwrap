"""Cheap offline smoke checks for local uploaded LAZ/TIF files."""
import argparse,hashlib,json,struct
from pathlib import Path
import numpy as np
import rasterio
from pyproj import Transformer
from lidar_preprocess import load_scan
from lidar_roof_surface import generate_wall_surface
from lidar_volume import generate_volume
from lidar_surface import STL_TRIANGLE


def check(attachments,output,bridge_run,building_run):
    root=Path(output);root.mkdir(parents=True,exist_ok=True);seen={};results=[];scans=[];rasters=[]
    for path in sorted(Path(attachments).rglob('*')):
        if path.suffix.lower() not in ('.laz','.tif'):continue
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            seen[digest]['copies'].append(str(path));continue
        record={'name':path.name,'sha256':digest,'copies':[str(path)]};seen[digest]=record;results.append(record)
        try:
            if path.suffix.lower()=='.tif':
                with rasterio.open(path) as raster:
                    if raster.crs is None:raise ValueError('Missing raster CRS')
                    for band in range(1,raster.count+1):
                        values=raster.read(band,masked=True)
                        if not values.count() or not np.isfinite(values.compressed()).all():raise ValueError('Invalid raster values')
                    record.update(shape=list(raster.shape),bands=raster.count,crs=str(raster.crs))
                    rasters.append((path.name,raster.crs,raster.bounds))
            else:
                scan=load_scan(path);p=scan.points;g=scan.attributes['classification_group']
                if not np.isfinite(p).all() or len(g)!=len(p) or scan.crs is None:raise ValueError('Invalid cloud or CRS')
                record.update(points=len(p),crs=scan.crs.to_string(),warnings=scan.warnings)
                scans.append((path.name,scan.crs,np.r_[p[:,:2].min(0),p[:,:2].max(0)]))
                reuse=bridge_run if path.name.startswith('aab51b6a') else building_run if path.name.startswith('64a30d2b') else None
                if reuse:
                    folder=Path(reuse);record['validation']='reused full-resolution run'
                else:
                    folder=root/path.stem;pre=folder/'preprocessed';pre.mkdir(parents=True)
                    rng=np.random.default_rng(42);ids=rng.choice(len(p),min(25000,len(p)),replace=False)
                    ids=np.unique(np.r_[ids,np.argmin(p,axis=0),np.argmax(p,axis=0)])
                    attributes={k:v[ids] for k,v in scan.attributes.items() if np.asarray(v).shape==(len(p),)}
                    np.savez_compressed(pre/'points.npz',points=p[ids],**attributes)
                    (pre/'metadata.json').write_text(json.dumps({'crs':scan.crs.to_string()}))
                    generate_wall_surface(pre/'points.npz',folder/'surface',resolution=32,refinement=1)
                    generate_volume(folder/'surface/surface.npz',folder/'volume',clearance=10)
                    record['validation']='25k-return, 32-grid offline smoke (no footprint retrieval)'
                for relative in ('surface/surface.stl','volume/volume.stl'):
                    stl=folder/relative
                    with stl.open('rb') as stream:header=stream.read(84)
                    n=struct.unpack('<I',header[80:84])[0]
                    if not n or stl.stat().st_size!=84+50*n:raise ValueError('Bad STL size')
                    triangles=np.memmap(stl,dtype=STL_TRIANGLE,mode='r',offset=84,shape=(n,))
                    if not np.isfinite(triangles['vertices']).all():raise ValueError('Nonfinite STL')
                volume=json.loads((folder/'volume/volume_metadata.json').read_text())
                if not volume['watertight_edges']:raise ValueError('Volume edge validation failed')
                record['output']=str(folder)
            record['status']='pass'
        except Exception as exc:record.update(status='fail',error=str(exc))
        print(path.name,record['status'],flush=True)
    overlaps=[]
    for name,crs,bounds in scans:
        for raster_name,target,extent in rasters:
            b=Transformer.from_crs(crs,target,always_xy=True).transform_bounds(*bounds)
            if min(b[2],extent.right)>max(b[0],extent.left) and min(b[3],extent.top)>max(b[1],extent.bottom):
                overlaps.append({'laz':name,'tif':raster_name})
    report={'scope':'Read every file and raster band; decimated offline mesh/volume smoke for legacy scans; reuse full current bridge/building runs. This is functional validation, not a geometry-quality sweep.',
            'unique_files':len(results),'uploaded_copies':sum(len(r['copies']) for r in results),
            'files':results,'overlapping_pairs':overlaps,'passed':all(r['status']=='pass' for r in results)}
    (root/'smoke-report.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise ValueError('An upload smoke check failed; see report')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--attachments',default='/workspace/attachments');p.add_argument('--output-dir',required=True)
    p.add_argument('--bridge-run',required=True);p.add_argument('--building-run',required=True);a=p.parse_args()
    check(a.attachments,a.output_dir,a.bridge_run,a.building_run)
