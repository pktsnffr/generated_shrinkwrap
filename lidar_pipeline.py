"""Generate a LiDAR-supported footprint surface and air volume in one run."""
import argparse
from pathlib import Path
import numpy as np
from lidar_preprocess import preprocess
from lidar_surface import MAX_PREVIEW_TRIANGLES, render_stl_preview
from lidar_volume import generate_volume
import lidar_roof_surface as roofs


def _render_pipeline_surface(output, surface, bounds, *, preview_name='surface-3d.png'):
    stl=output/'surface'/'surface.stl'
    image=output/'surface'/preview_name
    if surface.get('mesh_type')=='lidar-component-surface' and surface['triangle_count']<=400000:
        return render_stl_preview(stl,image,bounds=bounds,max_triangles=400000)
    if bounds is not None or surface['triangle_count'] <= MAX_PREVIEW_TRIANGLES:
        return render_stl_preview(stl,image,bounds=bounds)
    # Large adaptive surfaces can exceed the renderer's limit. Select a central
    # crop, and make it smaller until its complete facets fit the limit.
    with np.load(output/'surface'/'surface.npz',allow_pickle=False) as archive:
        if 'vertices' in archive:
            vertices=archive['vertices'][:,:2]
            low=vertices.min(axis=0); high=vertices.max(axis=0)
        else:
            low=np.array([archive['x'][0],archive['y'][0]])
            high=np.array([archive['x'][-1],archive['y'][-1]])
    origin=np.asarray(surface['mesh_origin'][:2]); center=(low+high)/2-origin
    half=(high-low)*0.4
    for _ in range(12):
        crop=np.r_[center-half,center+half]
        try:
            result=render_stl_preview(stl,image,bounds=crop)
            print('STL preview cropped to local XY bounds:',*[round(float(v),2) for v in crop])
            return result
        except ValueError as exc:
            if 'more than' not in str(exc): raise
            half*=0.7
    raise ValueError('Could not select an STL preview crop; set --render-bounds explicitly')


def run(input_path, output_dir, *, resolution=roofs.DEFAULT_RESOLUTION, clearance=10, osm_xml=None,
        ms_index=None, ms_cache=None, classification_previews=False, render=False,
        render_bounds=None, difference_map=False, tightness=roofs.DEFAULT_TIGHTNESS, refinement=roofs.DEFAULT_REFINEMENT, terrain=None,bridge_options=None):
    roofs.validate_settings(resolution,tightness,refinement)
    if bridge_options is not None:bridge_options.validate()
    if not np.isfinite(clearance) or clearance<=0:raise ValueError('clearance must be finite and positive')
    output=Path(output_dir)
    if output.exists(): raise ValueError('Choose a new output directory')
    output.mkdir(parents=True)
    pre=preprocess(input_path,output/'preprocessed',osm=osm_xml is None,osm_xml=osm_xml,
                   ms_buildings=True,ms_index=ms_index,ms_cache=ms_cache,
                   ms_allow_osm_fallback=True,osm_optional=osm_xml is None,classification_previews=classification_previews)
    extra={} if bridge_options is None else {'bridge_options':bridge_options}
    surf=roofs.generate_wall_surface(output/'preprocessed'/'points.npz',output/'surface',resolution=resolution,tightness=tightness,refinement=refinement,**extra)
    if terrain is not None:
        from lidar_terrain import preprocess_terrain
        preprocess_terrain(input_path,terrain,output/'terrain')
    volume=export_surface(output,surf,render=render,render_bounds=render_bounds,difference_map=difference_map,clearance=clearance)
    return pre,surf,volume


def export_surface(output, surface, *, render=False, render_bounds=None, difference_map=False, preview_name='surface-3d.png', clearance=10, points_path=None):
    """Export a closed air volume and optional validation assets for one mesh."""
    output=Path(output)
    volume=generate_volume(output/'surface'/'surface.npz',output/'volume',clearance=clearance)
    if render:
        _render_pipeline_surface(output,surface,render_bounds,preview_name=preview_name)
    if difference_map:
        from lidar_difference import difference_map as compare
        compare(points_path or output/'preprocessed'/'points.npz',output/'surface'/'surface.stl',
                output/'surface'/'surface_metadata.json',output/'difference')
        if surface.get('mesh_type') in ('lidar-roof-footprint-walls','lidar-component-surface'):
            from lidar_validation import regional_report
            regional_report(points_path or output/'preprocessed'/'points.npz',output/'surface'/'surface_metadata.json',
                            output/'difference'/'point-differences.npz',output/'difference'/'regions.json')
    return volume


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('input');p.add_argument('--output-dir',required=True)
    p.add_argument('--resolution',type=int,default=roofs.DEFAULT_RESOLUTION,help='Base grid samples per axis');p.add_argument('--clearance',type=float,default=10)
    p.add_argument('--osm-xml',help='Reuse an OSM snapshot');p.add_argument('--ms-index');p.add_argument('--ms-cache')
    p.add_argument('--classification-previews',action='store_true');p.add_argument('--render',action='store_true')
    p.add_argument('--render-bounds',nargs=4,type=float,metavar=('XMIN','YMIN','XMAX','YMAX'),help='Crop the STL preview in local metres')
    p.add_argument('--difference-map',action='store_true',help='Compare non-noise LiDAR returns with the exported STL')
    p.add_argument('--tightness',type=float,default=roofs.DEFAULT_TIGHTNESS,help='Surface tightness (0–1)')
    p.add_argument('--refinement',type=int,choices=(1,2),default=roofs.DEFAULT_REFINEMENT,help='Grid refinement multiplier')
    p.add_argument('--terrain',help='Collocated elevation TIF')
    p.add_argument('--no-bridge-components',action='store_true',help='Use the legacy single upper surface for classified bridges')
    p.add_argument('--bridge-deck-thickness',type=float,default=1.,help='Assumed hidden deck thickness in metres (default: 1)')
    p.add_argument('--bridge-cable-radius',type=float,default=.20,help='Modeled cable tube radius in metres (default: .20)')
    a=p.parse_args()
    from lidar_bridge import BridgeOptions
    try: pre,surface,volume=run(a.input,a.output_dir,resolution=a.resolution,clearance=a.clearance,osm_xml=a.osm_xml,ms_index=a.ms_index,ms_cache=a.ms_cache,classification_previews=a.classification_previews,render=a.render or a.render_bounds is not None,render_bounds=a.render_bounds,difference_map=a.difference_map,tightness=a.tightness,refinement=a.refinement,terrain=a.terrain,bridge_options=BridgeOptions(not a.no_bridge_components,a.bridge_deck_thickness,a.bridge_cable_radius))
    except (ValueError,OSError,EOFError,RuntimeError) as exc:p.exit(1,f'Topo Shrinko: {exc}\n')
    print(f"Wrote surface and volume STLs to {a.output_dir}; {surface.get('footprint_guidance',{}).get('supported_buildings',0)} LiDAR-supported buildings.")
    for warning in pre['warnings']:print(f'Warning: {warning}')

if __name__=='__main__':main()
