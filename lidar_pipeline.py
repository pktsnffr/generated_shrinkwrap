"""Generate a LiDAR-supported footprint surface and air volume in one run."""
import argparse
from pathlib import Path
from lidar_preprocess import preprocess
from lidar_surface import generate_surface, render_stl_preview
from lidar_volume import generate_volume


def run(input_path, output_dir, *, resolution=64, clearance=10, osm_xml=None,
        ms_index=None, ms_cache=None, classification_previews=False, render=False):
    output=Path(output_dir)
    if output.exists(): raise ValueError('Choose a new output directory')
    output.mkdir(parents=True)
    pre=preprocess(input_path,output/'preprocessed',osm=osm_xml is None,osm_xml=osm_xml,
                   ms_buildings=True,ms_index=ms_index,ms_cache=ms_cache,
                   ms_allow_osm_fallback=True,osm_optional=osm_xml is None,classification_previews=classification_previews)
    surf=generate_surface(output/'preprocessed'/'points.npz',output/'surface',resolution=resolution)
    volume=generate_volume(output/'surface'/'surface.npz',output/'volume',clearance=clearance)
    if render:
        render_stl_preview(output/'surface'/'surface.stl',output/'surface'/'surface-3d.png')
    return pre,surf,volume


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input');p.add_argument('--output-dir',required=True)
    p.add_argument('--resolution',type=int,default=64);p.add_argument('--clearance',type=float,default=10)
    p.add_argument('--osm-xml',help='Reuse an OSM snapshot');p.add_argument('--ms-index');p.add_argument('--ms-cache')
    p.add_argument('--classification-previews',action='store_true');p.add_argument('--render',action='store_true')
    a=p.parse_args()
    try: pre,surface,volume=run(a.input,a.output_dir,resolution=a.resolution,clearance=a.clearance,osm_xml=a.osm_xml,ms_index=a.ms_index,ms_cache=a.ms_cache,classification_previews=a.classification_previews,render=a.render)
    except (ValueError,OSError,EOFError,RuntimeError) as exc:p.exit(1,f'Topo Shrinko: {exc}\n')
    print(f"Wrote surface and volume STLs to {a.output_dir}; {surface.get('footprint_guidance',{}).get('supported_buildings',0)} LiDAR-supported buildings.")
    for warning in pre['warnings']:print(f'Warning: {warning}')

if __name__=='__main__':main()
