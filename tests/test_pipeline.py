from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lidar_pipeline import _render_pipeline_surface, export_surface, run
from lidar_surface import MAX_PREVIEW_TRIANGLES


class PipelineTests(unittest.TestCase):
    def test_large_surface_preview_uses_a_bounded_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp); (output/'surface').mkdir()
            np.savez(output/'surface'/'surface.npz',
                     vertices=np.array([[1000.,2000.,0.],[1100.,2100.,1.]]))
            meta={'triangle_count':MAX_PREVIEW_TRIANGLES+1,'mesh_origin':[1000.,2000.,0.]}
            def render(stl,image,*,bounds):
                if bounds[2]-bounds[0]>60:raise ValueError('more than the triangle limit')
                self.assertTrue(np.allclose(bounds,[22.,22.,78.,78.]))
                return 100,200000
            with patch('lidar_pipeline.render_stl_preview',side_effect=render) as preview:
                self.assertEqual(_render_pipeline_surface(output,meta,None),(100,200000))
                self.assertEqual(preview.call_count,2)

    def test_pipeline_difference_is_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch('lidar_pipeline.preprocess',return_value={'warnings':[]}), \
             patch('lidar_roof_surface.generate_wall_surface',return_value={'triangle_count':1}) as surface, \
             patch('lidar_pipeline.generate_volume',return_value={}), \
             patch('lidar_difference.difference_map') as compare:
            run('scan.laz',Path(tmp)/'default')
            compare.assert_not_called()
            self.assertEqual(surface.call_args.kwargs,{'resolution':100,'tightness':.85,'refinement':2})
            output=Path(tmp)/'with-difference'
            run('scan.laz',output,difference_map=True)
            compare.assert_called_once_with(output/'preprocessed'/'points.npz',
                output/'surface'/'surface.stl',output/'surface'/'surface_metadata.json',
                output/'difference')



class ExportTests(unittest.TestCase):
    def test_shared_export_keeps_clearance_and_reuses_preprocessed_points(self):
        output=Path('/tmp/example-model');points=Path('/tmp/shared/points.npz')
        with patch('lidar_pipeline.generate_volume',return_value={}) as volume, \
             patch('lidar_difference.difference_map') as compare:
            export_surface(output,{},clearance=25,points_path=points,difference_map=True)
            volume.assert_called_once_with(output/'surface'/'surface.npz',output/'volume',clearance=25)
            compare.assert_called_once_with(points,output/'surface'/'surface.stl',
                output/'surface'/'surface_metadata.json',output/'difference')

    def test_invalid_settings_do_not_start_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmp,patch('lidar_pipeline.preprocess') as preprocess:
            output=Path(tmp)/'invalid'
            for settings in ({'refinement':3},{'clearance':-1},{'clearance':float('nan')}):
                with self.subTest(settings=settings),self.assertRaises(ValueError):run('scan.laz',output,**settings)
            preprocess.assert_not_called();self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()
