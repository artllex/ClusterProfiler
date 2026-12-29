# Cluster Profiler

**[Original source · cluster_profiler.py](cluster_profiler.py)**

Which features make one cluster different from the rest of the population? Cluster Profiler groups mixed tabular data and builds a short profile for each group. You can apply the fitted model to new rows without refitting it.

The linked file preserves the historical implementation, comments and any embedded examples unchanged. It may depend on the original project environment.

## Standalone example

The [adapted implementation and usage notes](examples/README.md) live separately in `examples/`. The dependency list, synthetic demo and tests in that directory apply to the adapted implementation.

```bash
cd examples
python -m pip install -r requirements.txt
python example.py
python -m pytest -q
```
