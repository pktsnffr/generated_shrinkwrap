"""Discover National Map point clouds and prepare a bounded full-density crop.

The plan preserves source data for inspection. It never silently fuses surveys
with unresolved vertical references, accuracy or acquisition dates.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from pyproj import Transformer

PRODUCTS='https://tnmaccess.nationalmap.gov/api/v1/products'


def cached_json(url,cache):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    path=cache/(hashlib.sha256(url.encode()).hexdigest()+'.json')
    if path.is_file() and time.time()-path.stat().st_mtime<86400:return json.loads(path.read_text())
    with urlopen(Request(url,headers={'User-Agent':'TopoShrinko/USGS-discovery'}),timeout=45) as response:
        raw=response.read(5_000_001)
    if len(raw)>5_000_000:raise ValueError('Discovery response exceeds 5 MB; reduce the search area')
    result=json.loads(raw);path.write_text(json.dumps(result,indent=2)+'\n');return result


def discovery_plan(metadata,output,*,ept_url=None,fetch=cached_json):
    """Query once per AOI, cache metadata, and write a crop-only PDAL plan."""
    meta=json.loads(Path(metadata).read_text());out=Path(output)
    if out.exists():raise ValueError('Choose a new output directory')
    crs=meta.get('crs_wkt') or meta.get('crs')
    if not crs:raise ValueError('Scan CRS is required for source discovery')
    lo=meta['bounds']['min'];hi=meta['bounds']['max'];bounds=(lo[0],lo[1],hi[0],hi[1])
    bbox=Transformer.from_crs(crs,4326,always_xy=True).transform_bounds(*bounds)
    url=PRODUCTS+'?'+urlencode({'datasets':'Lidar Point Cloud (LPC)','bbox':','.join(map(str,bbox)),'max':100,'outputFormat':'JSON'})
    out.mkdir(parents=True);cache=out.parent/'usgs-metadata-cache';products=fetch(url,cache);items=products.get('items',[])
    result={'query_url':url,'bbox_wgs84':bbox,'total_products':products.get('total'),
            'listing_complete':products.get('total',len(items))<=len(items),
            'products':[{'title':i.get('title'),'publication_date':i.get('publicationDate'),'download':i.get('downloadURL'),'metadata':i.get('vendorMetaUrl') or i.get('metaUrl'),'bytes':i.get('sizeInBytes')} for i in items],
            'approved_for_fusion':False,'alignment_requirements':['Verify acquisition dates and changes; publication is not acquisition.',
            'Resolve source and existing elevation units, vertical datum and geoid realization.',
            'Transform both sources to a common metric horizontal and vertical reference using available datum grids.',
            'Check stable-ground residuals and coverage; do not fit a free vertical shift to hide an unknown datum.',
            'Preserve provenance, classifications and withheld/noise flags; avoid duplicate upstream surveys.']}
    if ept_url:
        ept=fetch(ept_url,cache);srs=ept.get('srs',{});source_crs=srs.get('wkt') or ('EPSG:'+str(srs['horizontal']) if srs.get('horizontal') else None)
        if not source_crs:raise ValueError('EPT source CRS is missing')
        crop=Transformer.from_crs(crs,source_crs,always_xy=True).transform_bounds(*bounds)
        ept_bounds=ept.get('boundsConforming') or ept.get('bounds')
        if ept_bounds and (crop[2]<ept_bounds[0] or crop[0]>ept_bounds[3] or crop[3]<ept_bounds[1] or crop[1]>ept_bounds[4]):raise ValueError('EPT project does not overlap the scan')
        schema={d['name']:d for d in ept.get('schema',[])}
        scales={c:schema.get(c,{}).get('scale') for c in ('X','Y','Z')}
        if any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in scales.values()):raise ValueError('Explicit source XYZ scales are required to avoid loss of source precision')
        writer={'type':'writers.las','filename':'source-crop.laz','compression':'laszip','a_srs':source_crs,'minor_version':4,'dataformat_id':6,'extra_dims':'all'}
        for c,v in scales.items():
            offset=schema[c].get('offset',0)
            if not isinstance(offset,(int,float)) or not math.isfinite(offset):raise ValueError('Source coordinate offsets must be finite')
            writer['scale_'+c.lower()]=v;writer['offset_'+c.lower()]=offset
        pipeline={'pipeline':[{'type':'readers.ept','filename':ept_url,'bounds':f'([{crop[0]},{crop[2]}],[{crop[1]},{crop[3]}])','resolution':0},
                    writer]}
        (out/'crop-pipeline.json').write_text(json.dumps(pipeline,indent=2)+'\n')
        result['ept']={'url':ept_url,'points_in_project':ept.get('points'),'source_crs':source_crs,'crop_bounds_source_xy':crop,'source_vertical_reference':srs.get('vertical'),'resolution':0,'warning':'Crop only in source coordinates; full source density requested. No registration, reprojection or fusion has been performed.'}
    (out/'discovery.json').write_text(json.dumps(result,indent=2)+'\n');return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('metadata');p.add_argument('--output-dir',required=True);p.add_argument('--ept-url',help='Verified EPT asset URL from project/STAC metadata')
    a=p.parse_args()
    try:r=discovery_plan(a.metadata,a.output_dir,ept_url=a.ept_url)
    except (ValueError,OSError,KeyError) as e:p.exit(1,f'Topo Shrinko USGS: {e}\n')
    print(f"Found {r['total_products']} products. Source-crop plan only; fusion requires datum and survey validation.")

if __name__=='__main__':main()
