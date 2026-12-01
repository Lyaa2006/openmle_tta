import unittest
import importlib.util
import numpy as np
from tta_template_tool import template_tool


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.data = {'past_predictions': np.ones((4, 2, 2)),
                     'past_targets': np.full((4, 2, 2), 3.),
                     'current_forecast': np.ones((2, 2))}

    def test_discovery_and_selected_channels(self):
        info = template_tool('describe', template='robust_residual')
        self.assertEqual(info['options']['strength']['default'], .5)
        self.data['channel_indices'] = [1]
        out = template_tool('run', template='robust_residual', data=self.data)
        np.testing.assert_allclose(out['prediction'], [[1, 1], [2, 2]])

    def test_future_labels_rejected(self):
        self.data.update(history_available_at=['2024-01-01'] * 3 + ['2024-01-03'], issued_at='2024-01-02')
        with self.assertRaisesRegex(ValueError, 'not yet available'):
            template_tool('run', template='robust_residual', data=self.data)

    def test_lowrank_does_not_fill_unsupported_cells(self):
        self.data['past_targets'][:, 0, 0] = np.nan
        out = template_tool('run', template='lowrank_residual', data=self.data,
                            options={'rank': 1, 'direct_fraction': 0})
        self.assertEqual(out['prediction'][0, 0], 1)
        self.assertGreater(out['prediction'][1, 1], 1)

    def test_conditional_fit_and_missing_current_features(self):
        self.data['past_features'] = np.zeros((4, 2, 2, 1))
        self.data['current_features'] = np.zeros((2, 2, 1))
        self.data['current_features'][0, 0, 0] = np.nan
        out = template_tool('run', template='conditional_ridge', data=self.data,
                            options={'min_support': 3})
        np.testing.assert_allclose(out['prediction'], [[1, 2], [2, 2]])
        self.assertEqual(out['diagnostics']['training_samples'], 16)

    def test_templates_no_support_and_phase(self):
        self.data['past_targets'][:] = np.nan
        for name in ('robust_residual', 'affine_residual', 'lowrank_residual'):
            np.testing.assert_allclose(template_tool('run', template=name, data=self.data)['prediction'], 1)
        self.data['past_targets'][:] = 3
        self.data.update(past_phases=[0, 1, 0, 1], current_phase=0)
        np.testing.assert_allclose(template_tool('run', template='periodic_residual', data=self.data,
                                   options={'min_support': 2})['prediction'], 2)

    def test_state_analogue(self):
        self.data.update(past_states=np.zeros((4, 2, 1)), current_state=np.zeros((2, 1)))
        out = template_tool('run', template='state_analogue', data=self.data,
                            options={'neighbors': 3, 'min_support': 3})
        np.testing.assert_allclose(out['prediction'], 2)

    @unittest.skipUnless(importlib.util.find_spec('sklearn'), 'scikit-learn not installed')
    def test_nonlinear_fit(self):
        self.data.update(past_features=np.zeros((4, 2, 2, 1)),
                         current_features=np.zeros((2, 2, 1)))
        out = template_tool('run', template='nonlinear_residual', data=self.data,
                            options={'min_support': 3, 'max_iter': 2})
        self.assertTrue(out['diagnostics']['model_fitted'])
        np.testing.assert_allclose(out['prediction'], 2)


if __name__ == '__main__':
    unittest.main()
