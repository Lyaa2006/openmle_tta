# Standalone TTA template tool

A single Python entry point discovers, describes, and runs extensible residual-correction templates. This package is independent of Trigger, KEV, Planner, and OpenMLE. Templates are research starting points, not guarantees of improvement; they correct a frozen model's point forecast and do not update its weights. The nonlinear sidecar trains a separate model on completed labels.

Requirements: Python 3.10+ and NumPy. `nonlinear_residual` additionally requires scikit-learn. Run from the workspace root or add it to `PYTHONPATH`.

```python
import numpy as np
from tta_template_tool import template_tool

print([item['name'] for item in template_tool('list')['templates']])
print(template_tool('describe', template='robust_residual'))

# Three completed origins, two channels, two forecast leads.
past = np.full((3, 2, 2), 10.0)
target = past + 2.0
result = template_tool('run', template='robust_residual', data={
    'past_predictions': past,
    'past_targets': target,
    'current_forecast': np.full((2, 2), 10.0),
    'channel_indices': [0],
    'history_available_at': ['2024-01-02', '2024-01-03', '2024-01-04'],
    'issued_at': '2024-01-04',
}, options={'window': 3, 'min_support': 3, 'strength': 0.5})
print(result['prediction'])  # [[11., 11.], [10., 10.]]
print(result['diagnostics'])
```

`list` and `describe` return descriptions, required additional inputs, options and defaults. Read the implementation files in `methods/` to inspect or modify a template. `run` returns a NumPy `prediction` array and diagnostics; convert arrays with `.tolist()` when serializing to JSON. A template is selected explicitly; no automatic method or channel selection is performed.

## Input contract

- `past_predictions` and `past_targets`: `[history, channel, lead]`; `current_forecast`: `[channel, lead]`. History is ordered by forecast origin, oldest first. `window` counts origins, not days. All origins supplied must have completed and their labels must have arrived before the current issue time.
- `history_mask` is optional, with the history array shape. False entries and non-finite prediction/target pairs are excluded. `current_forecast` must be finite. Empty history is not supported.
- `history_available_at` (`[history]`) and `issued_at` (scalar) may be supplied together. Each availability time must be no later than issue time. Without them, completion is the caller's responsibility. These checks cannot establish the provenance of labels or features.
- `channel_indices` optionally selects distinct zero-based channels for output correction. Fitting still uses all supplied channels where the method shares information. The caller selects channels without using current future labels.
- `strength` is a common option from 0 to 1, default 0.5. Unsupported cells or samples receive zero correction where documented. `prediction = current_forecast + strength * correction` on selected channels.
- `periodic_residual` requires `past_phases` `[history]` and scalar `current_phase`; `state_analogue` requires `past_states` `[history, channel, feature]` and `current_state` `[channel, feature]`, with optional paired phase inputs.
- `conditional_ridge` and `nonlinear_residual` require `past_features` `[history, channel, lead, feature]` and `current_features` `[channel, lead, feature]`. They also use the base forecast as a feature and fit one shared model across all supplied channels and leads. Use archived forecasts, not observed future weather. Historical features must be reconstructed as available at their respective forecast issue times; current features must be available at the current issue time. Rows with missing features are excluded and current cells with missing features remain unchanged.

Available methods: `robust_residual`, `affine_residual`, `periodic_residual`, `state_analogue`, `lowrank_residual`, `conditional_ridge`, and `nonlinear_residual`. Conditional adapters are generic implementations of the research mechanisms, not exact reproductions of the prior experiments. See [research evidence](../experiments/cross_dataset_tta/README.md) and [localized experiments](../experiments/localized_tta/README.md) for configurations, positive and negative results, and limitations. These experiments are exploratory and do not establish future performance.

To add a method, create a module under `methods/`, decorate a function with `register`, and return `(correction, diagnostics)`. The correction must be finite and match `[channel, lead]`. The function receives the validated context and keyword options; its docstring and signature feed `describe`. New modules are discovered on first use in each Python process.

Run the standalone checks with `python -m unittest discover -s tta_template_tool/tests`.
