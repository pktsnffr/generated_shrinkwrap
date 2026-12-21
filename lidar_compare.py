"""Run the 2x2 roof/wall validation and refresh the README image gallery."""
import argparse,json,shutil,hashlib
from pathlib import Path
from lidar_roof_surface import DEFAULT_RESOLUTION, generate_wall_surface
from lidar_surface import render_stl_preview
from lidar_pipeline import export_surface


def gallery(output,readme,terrain=None,preprocessed=None):
    output=Path(output);readme=Path(readme)
    destination=readme.parent/'examples'/'roof-validation';destination.mkdir(parents=True,exist_ok=True)
    lines=['<!-- roof-validation:start -->','## Current roof and wall validation','',
           'Validation inputs: `64a30d2b-d17e-40ee-9622-79d02d3e53ce.laz` and `991f5e00-a305-43f6-9ea3-8e3af7bb5578.tif`. Use this pair for future visual comparisons. Gray faces carry height-colored vertices. The angled reference supplied with the request is qualitative only.','']
    lines.extend(['![Setting comparison](examples/roof-validation/comparison.png)','','<details>','<summary>All validation images</summary>',''])
    rows=[];results=[]
    for t in (.35,.85):
        for r in (1,2):
            name=f't{t}-r{r}';folder=output/name
            meta=json.loads((folder/'surface/surface_metadata.json').read_text())
            diff=json.loads((folder/'difference/difference-metadata.json').read_text())
            v=json.loads((folder/'volume/volume_metadata.json').read_text());f=meta['footprint_guidance']
            results.append({'setting':name,'triangles':meta['triangle_count'],'buildings':f['supported_buildings'],
                'microsoft_buildings':sum(b['source']=='microsoft' for b in f['buildings']),
                'osm_fallback_buildings':sum(b['source']=='osm' for b in f['buildings']),
                'spike_cells_removed':f['spike_cells_removed'],'primitive_components':f['primitive_components'],
                'volume_paired_edges':v['watertight_edges'],
                'stl_sha256':hashlib.sha256((folder/'surface/surface.stl').read_bytes()).hexdigest(),
                'comparison':{k:diff[k] for k in ('non_noise_matched','non_noise_outside_stl_xy','above_1m','below_minus_1m','min_m','max_m')}})
            regional=folder/'difference/regions.json'
            checks=json.loads(regional.read_text()) if regional.is_file() else {}
            results[-1]['regional_validation']=checks
            cohorts=checks.get('nearest_triangle_3d',{}).get('cohorts',{})
            roof=cohorts.get('roof_core_upper_returns',{}).get('after',{}).get('p95_m')
            wall=cohorts.get('source_exterior_wall_band',{}).get('after',{}).get('p95_m')
            roof_label=f'{roof:.2f}' if roof is not None else 'n/a';wall_label=f'{wall:.2f}' if wall is not None else 'n/a'
            rows.append(f"| {t} | {r} | {meta['triangle_count']} | {meta['footprint_guidance']['supported_buildings']} | {diff['above_1m']} | {diff['below_minus_1m']} | {roof_label} | {wall_label} |")
            lines.extend([f'### Tightness {t}, refinement {r}',''])
            for src,kind in [('surface/vertices.png','vertices'),('surface/detail.png','detail'),('surface/surface.png','top-view'),('difference/difference-map.png','difference')]:
                target=destination/f'{name}-{kind}.png';shutil.copyfile(folder/src,target)
                lines.extend([f'![{name} {kind}](examples/roof-validation/{target.name})',''])
    if preprocessed:
        target=destination/'lidar-contour.png';shutil.copyfile(Path(preprocessed)/'contour.png',target)
        lines.extend(['### LiDAR contour','',f'![LiDAR contour](examples/roof-validation/{target.name})',''])
    if terrain:
        target=destination/'terrain-contour.png';shutil.copyfile(Path(terrain)/'terrain_contour.png',target)
        lines.extend(['### LiDAR and TIF contour with WGS84 corner coordinates','',f'![Terrain contour](examples/roof-validation/{target.name})',''])
    lines.extend(['</details>',''])
    (destination/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.image import imread
    fig=Figure(figsize=(16,10),layout='constrained');FigureCanvasAgg(fig)
    for ax,(t,r) in zip(fig.subplots(2,2).ravel(),[(.35,1),(.35,2),(.85,1),(.85,2)]):
        ax.imshow(imread(destination/f't{t}-r{r}-detail.png'));ax.set_title(f'Tightness {t}, refinement {r}');ax.axis('off')
    fig.savefig(destination/'comparison.png',dpi=120)
    lines.extend(['| Tightness | Refinement | Triangles | Buildings | Returns >1 m above | Returns >1 m below | Roof-core p95 3D (m) | Exterior-band p95 3D (m) |','|---|---|---|---|---|---|---|---|',*rows,'',
        'Smoothing intentionally relaxes point contact. Below-surface returns include occlusion and overwrap; above-surface returns indicate geometry simplified below measurements. Neither is a 3D completeness metric. The 3D columns use up to 128 deterministic samples per region; accepted-outline changes can change the sampled cohort. Elevation units are assumed metres because the LAS does not declare them. Floor-shadow support means a deficit of classified-ground density, not an optical shadow.','<!-- roof-validation:end -->'])
    text=readme.read_text();start=text.find('<!-- roof-validation:start -->')
    if start>=0:text=text[:start]+text[text.index('<!-- roof-validation:end -->',start)+len('<!-- roof-validation:end -->'):]
    readme.write_text(text.rstrip()+'\n\n'+'\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('preprocessed');p.add_argument('--output-dir',required=True);p.add_argument('--readme',default='README.md');p.add_argument('--terrain-output')
    a=p.parse_args();out=Path(a.output_dir)
    for t in (.35,.85):
        for r in (1,2):
            dest=out/f't{t}-r{r}'
            surface=generate_wall_surface(Path(a.preprocessed)/'points.npz',dest/'surface',resolution=DEFAULT_RESOLUTION,tightness=t,refinement=r)
            export_surface(dest,surface,render=True,difference_map=True,preview_name='vertices.png',points_path=Path(a.preprocessed)/'points.npz')
            render_stl_preview(dest/'surface/surface.stl',dest/'surface/detail.png',bounds=(160,220,450,500))
    gallery(out,a.readme,a.terrain_output,a.preprocessed)

if __name__=='__main__':main()
