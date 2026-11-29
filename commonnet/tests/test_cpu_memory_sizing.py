"""CPU placement budgets use BF16 geometry and allow small slices of the flagship."""
import unittest
from unittest import mock
from types import SimpleNamespace
from commonnet.node import Node, Hardware, choose_cpu_dtype
from commonnet.mesh.manifest import Manifest, ManifestError
from commonnet.mesh import placement
from commonnet.node import resolve_network

class CpuMemorySizing(unittest.TestCase):
    def setUp(self):
        self.manifest, _ = resolve_network('dht', [], {})
    def test_budget_tracks_real_bf16_decoder_and_endpoint_weight_sizes(self):
        h, kv, ffn = 7168, 8*128, 22016
        weights = (2*h*h + 2*h*kv + 3*h*ffn + 2*h)*2/2**30
        self.assertAlmostEqual(weights, 1.1006126403808594)
        self.assertGreater(self.manifest.per_layer('cpu'), weights)
        self.assertLessEqual(self.manifest.per_layer('cpu'), weights*1.15)
        self.assertGreaterEqual(self.manifest.io_gib['cpu'], 166912*h*2/2**30)
    def test_reported_8_98_gib_laptop_gets_a_fitting_slice_of_same_model(self):
        window=placement.choose_window(self.manifest, [], 8.98, 'cpu')
        self.assertEqual(self.manifest.model['name'], 'Nanbeige4.3-33B')
        self.assertLess(window[1]-window[0], 8)
        self.assertLessEqual(self.manifest.window_gib(*window,'cpu'),8.98)
        self.assertEqual(window[0],0)
    def test_cpu_without_fast_bf16_still_fits_after_float32_budget_adjustment(self):
        dtype, hw = choose_cpu_dtype(self.manifest, Hardware('cpu',8.98,'CPU'), False)
        window=placement.choose_window(self.manifest,[],hw.gib,'cpu')
        self.assertEqual(dtype,'float32')
        self.assertLessEqual(self.manifest.window_gib(*window,'cpu')*2,8.98)

    def test_extra_local_chat_weights_cannot_overcommit_a_serving_cpu(self):
        node=Node.__new__(Node)
        node.hw=Hardware('cpu',4.49,'CPU')
        node.cpu_dtype='float32'
        node.manifest=self.manifest
        node.window=(0,1)
        with mock.patch('commonnet.hub.Hub') as download:
            with self.assertRaisesRegex(RuntimeError,'CPU contribution is running'):
                node._default_api_backend(SimpleNamespace(manifest=self.manifest))
        download.assert_not_called()

    def test_cpu_only_laptops_can_complete_the_model_without_missing_layers(self):
        peers=[]
        for i in range(15):
            window=placement.choose_window(self.manifest,peers,8.98,'cpu')
            peers.append(dict(peer=str(i),backend='cpu',window=window,state='up'))
            if all(placement.coverage(self.manifest,peers)):break
        self.assertTrue(all(placement.coverage(self.manifest,peers)))
        route=placement.best_route(self.manifest,peers)
        self.assertEqual(route[0].window[0],0)
        self.assertEqual(route[-1].window[1],52)
        for hop in route:self.assertLessEqual(self.manifest.window_gib(*hop.window,'cpu'),8.98)
    def test_old_gpu_windows_remain_valid_and_new_gpu_placement_is_unchanged(self):
        old=(0,9,18,26,35,44,52)
        for backend in ['mlx','nf4','webgpu']:
            self.assertEqual(self.manifest.boundaries_for(backend),old)
            for a,b in self.manifest.windows_fitting(64,backend):
                self.assertIn(a,old);self.assertIn(b,old)
        for a,b in zip(old,old[1:]):self.assertTrue(self.manifest.is_window(a,b))
    def test_minimum_memory_uses_backend_allowed_windows_not_first_endpoint(self):
        self.assertAlmostEqual(self.manifest.minimum_window_gib('cpu'),1.9)
        self.assertAlmostEqual(self.manifest.minimum_window_gib('mlx'),3.5)
    def test_backend_boundaries_must_be_ordered_valid_model_boundaries(self):
        for invalid in [[0,53],[0,2,1,52],[0,1],[0,True,52]]:
            data=self.manifest.to_dict(); data['model']={**data['model'],'backend_boundaries':{'cpu':invalid}}
            with self.subTest(invalid=invalid), self.assertRaises(ManifestError): Manifest.from_dict(data)

if __name__=='__main__':unittest.main()
