"""Retrieve Microsoft GlobalML building footprints covering a LiDAR scan."""
import csv
import gzip
import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform
from shapely.strtree import STRtree
import shapely

INDEX_URL = 'https://bfppub.blob.core.windows.net/%24web/2026-11-12/dataset-links.csv'
MAX_TILES = 256
POINT_BATCH = 500_000


def quadkeys(bounds, level=9, margin_m=100.0):
    west,south,east,north=map(float,bounds)
    if not all(math.isfinite(v) for v in bounds) or not (-180 <= west <= east <= 180 and -85.05112878 <= south <= north <= 85.05112878):
        raise ValueError('Scan bounds must be non-wrapping WGS84 within Web Mercator latitude limits')
    n=1<<level
    if not math.isfinite(margin_m) or margin_m < 0: raise ValueError('Tile margin must be finite and nonnegative')
    # Fetch adjacent tiles if the scan is near a tile boundary, to catch
    # buildings whose indexing point falls just outside the scan's tile.
    buffer_tiles=margin_m*n/(40075016.68557849*math.cos(math.radians(max(abs(south),abs(north)))))
    def tile_float(lon,lat):
        return ((lon+180)/360*n,(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n)
    left,bottom=tile_float(west,south);right,top=tile_float(east,north)
    x0=math.floor(left-buffer_tiles);x1=math.floor(right+buffer_tiles)
    y0=max(0,math.floor(top-buffer_tiles));y1=min(n-1,math.floor(bottom+buffer_tiles))
    if (x1-x0+1)*(y1-y0+1)>MAX_TILES: raise ValueError('Scan covers too many Microsoft tiles; crop the input')
    return sorted({''.join(str(((((x % n)>>i)&1)+2*((y>>i)&1))) for i in range(level-1,-1,-1)) for x in range(x0,x1+1) for y in range(y0,y1+1)})


def cached_resource(url, cache):
    """Cache by complete URL; publish only after a full successful download."""
    if urlparse(str(url)).scheme == '':
        path=Path(url)
        if not path.is_file(): raise ValueError(f'Local data file not found: {path}')
        return path
    if urlparse(str(url)).scheme != 'https': raise ValueError('Remote Microsoft data URLs must use HTTPS')
    target=Path(cache)/(hashlib.sha256(str(url).encode()).hexdigest()+'.data')
    if target.is_file(): return target
    with NamedTemporaryFile(dir=cache, prefix='ms-download-', delete=False) as f:
        temp=Path(f.name)
        try:
            with urlopen(Request(str(url),headers={'User-Agent':'TopoShrinko/1.0 (building footprints)'}), timeout=120) as response:
                shutil.copyfileobj(response,f,1024*1024)
                expected=response.headers.get('Content-Length')
                if expected is not None and f.tell() != int(expected): raise OSError('Incomplete Microsoft data download')
            temp.replace(target)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    return target


def load_buildings(scan, *, index=INDEX_URL, cache=None):
    if scan.crs is None: raise ValueError('Microsoft buildings require a known LiDAR CRS')
    points=scan.points
    transformer=Transformer.from_crs(scan.crs,4326,always_xy=True)
    bbox=transformer.transform_bounds(points[:,0].min(),points[:,1].min(),points[:,0].max(),points[:,1].max(),densify_pts=21)
    keys=quadkeys(bbox)
    with TemporaryDirectory(prefix='topo-ms-') as temporary:
        cache=Path(cache) if cache else Path(temporary)
        cache.mkdir(parents=True,exist_ok=True)
        index_path=cached_resource(index,cache)
        with open(index_path,newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            if not {'QuadKey','Url','Location'}.issubset(reader.fieldnames or []): raise ValueError('Microsoft index missing expected columns')
            rows=[r for r in reader if r['QuadKey'] in keys]
        urls=sorted({r['Url'] for r in rows})
        bounds=box(*bbox)
        features=[];seen=set();partitions=[]
        for url in urls:
            local=cached_resource(url,cache)
            matches=0
            with gzip.open(local,'rt',encoding='utf-8') as stream:
                for line in stream:
                    if not line.strip(): continue
                    feature=json.loads(line)
                    raw=feature.get('geometry') or {}
                    kind=raw.get('type')
                    if kind not in ('Polygon','MultiPolygon'): continue
                    try:
                        rings=raw['coordinates'] if kind == 'Polygon' else [ring for polygon in raw['coordinates'] for ring in polygon]
                        coords=[xy for ring in rings for xy in ring]
                        xmin=min(xy[0] for xy in coords); xmax=max(xy[0] for xy in coords)
                        ymin=min(xy[1] for xy in coords); ymax=max(xy[1] for xy in coords)
                    except (KeyError,TypeError,ValueError,IndexError):
                        continue
                    if xmax < bbox[0] or xmin > bbox[2] or ymax < bbox[1] or ymin > bbox[3]: continue
                    geom=shape(raw)
                    if geom.is_empty or not geom.is_valid or not geom.intersects(bounds): continue
                    # Microsoft records have no stable per-feature ID; hash raw geometry.
                    digest=hashlib.sha256(geom.wkb).hexdigest()
                    if digest in seen: continue
                    seen.add(digest)
                    feature['id']='ms/'+digest
                    props=feature.get('properties') or {}
                    feature['properties']=props
                    props['source']='Microsoft GlobalMLBuildingFootprints'
                    props['source_partition']=url
                    features.append(feature);matches+=1
            partitions.append({'url':url,'features_intersecting_scan_bbox':matches})
        found=sorted({r['QuadKey'] for r in rows})
        info={'index':str(index),'bbox_wgs84':bbox,'quadkeys':keys,'indexed_quadkeys':found,'missing_quadkeys':sorted(set(keys)-set(found)),
              'tile_search_margin_m':100.0,'catalogue_entries':[{'quadkey':r['QuadKey'],'location':r['Location'],'url':r['Url'],'size':r.get('Size'),'upload_date':r.get('UploadDate')} for r in rows], 'partitions':partitions,'feature_count':len(features),'license':'CDLA-Permissive-2.0','source':'https://github.com/microsoft/GlobalMLBuildingFootprints',
              'note':'Tile presence does not prove completeness. Footprints are image-derived 2D predictions; missing footprints are not evidence of absence.'}
        return features,info


def topdown_labels(scan, ms_features, osm_result=None):
    """Return per-point map class/source while preserving original LAS classes."""
    n=len(scan.points)
    categories=np.zeros(n,dtype=np.uint8)
    if osm_result is not None:
        categories[:]=osm_result[0]
    elif 'classification_group' in scan.attributes:
        groups=scan.attributes['classification_group']
        for group,code in ((1,1),(2,5),(3,6),(4,2),(5,3),(6,9),(7,8)):
            categories[groups==group]=code
    sources=np.zeros(n,dtype=np.uint8)
    if osm_result is not None:
        offsets,matches,features=osm_result[1:4]
        mask=np.array([f['geometry']['type'] in ('Polygon','MultiPolygon') and any(f['properties']['tags'].get(k) not in (None,'no') for k in ('building','building:part')) for f in features],dtype=bool)
        pos=np.flatnonzero(mask[matches])
        ids=np.searchsorted(offsets,pos,side='right')-1
        sources[ids]=1
        categories[ids]=3
    if ms_features:
        tx=Transformer.from_crs(4326,scan.crs,always_xy=True).transform
        tree=STRtree([transform(tx,shape(f['geometry'])) for f in ms_features])
        # Index footprints once; bound the in-memory point batch for large scans.
        for start in range(0,n,POINT_BATCH):
            chunk=scan.points[start:start+POINT_BATCH]
            hits=tree.query(shapely.points(chunk[:,0],chunk[:,1]),predicate='intersects')
            ids=np.unique(hits[0])+start
            sources[ids]=2
            categories[ids]=3
    return categories,sources


def render_topdown(path, grid_path, scan, preview, display, ms_features, osm_result=None):
    """Draw source-prioritized polygon coverage; return the raster source grid."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    from matplotlib.collections import LineCollection
    dx=float(preview.x[1]-preview.x[0]);dy=float(preview.y[1]-preview.y[0])
    affine=from_origin(preview.x[0]-dx/2,preview.y[-1]+dy/2,dx,dy)
    tx=Transformer.from_crs(4326,scan.crs,always_xy=True).transform
    ms=[transform(tx,shape(f['geometry'])) for f in ms_features]
    osm=[]
    if osm_result is not None:
        for f in osm_result[3]:
            tags=f['properties']['tags']
            if f['geometry']['type'] in ('Polygon','MultiPolygon') and any(tags.get(k) not in (None,'no') for k in ('building','building:part')):
                osm.append(transform(tx,shape(f['geometry'])))
    gridshape=preview.z.shape
    def burn(geometries):
        return rasterize(((g,1) for g in geometries),out_shape=gridshape,transform=affine,fill=0,dtype='uint8')[::-1] if geometries else np.zeros(gridshape,dtype='uint8')
    sources=burn(osm);sources[burn(ms)>0]=2
    np.savez_compressed(grid_path,x=preview.x,y=preview.y,building_source=sources)
    fig=Figure(figsize=(9,7),layout='constrained');FigureCanvasAgg(fig);ax=fig.subplots()
    grid=np.meshgrid(preview.x,preview.y) if display.transform is not None else (preview.x,preview.y)
    x,y=display.xy(*grid)
    ax.pcolormesh(x,y,preview.z/display.metres_per_z,cmap='Greys',shading='nearest',alpha=.6)
    cats=np.ma.masked_equal(sources,0)
    ax.pcolormesh(x,y,cats,cmap=ListedColormap(['#e79a32','#2368be']),norm=BoundaryNorm([.5,1.5,2.5],2),shading='nearest',alpha=.8)
    if preview.lines:
        ax.add_collection(LineCollection([np.column_stack(display.xy(line[:,0],line[:,1])) for _,line in preview.lines],colors='#29312b',linewidths=.4,alpha=.6))
    handles=[Patch(color='#2368be',label='Microsoft footprint')]
    if osm_result is not None: handles.append(Patch(color='#e79a32',label='OSM fallback'))
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(1.01,1),title='Building source')
    ax.set(title='Top-down building footprints and LiDAR contours',xlabel=f'X ({display.x})',ylabel=f'Y ({display.y})',xlim=(x.min(),x.max()),ylim=(y.min(),y.max()),aspect='equal')
    ax.ticklabel_format(useOffset=False)
    fig.text(.01,.01,'Microsoft GlobalMLBuildingFootprints (CDLA-Permissive-2.0); © OpenStreetMap contributors',fontsize=7)
    fig.savefig(path,dpi=150)
    return sources
