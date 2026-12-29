# FAQ and troubleshooting

### Why does sklearn skip check_estimator?

The estimator tags set two_d_array to false. Standard checks on current sklearn skip rank-specific estimators. The local matrix exercises cloning, fitted-state errors, repeated fitting, pipeline transforms, serialization and cross-validation with actual sequences. Use `SequenceScaler` before a recurrent model.

### Why are validation scores suspiciously high?

Check that targets lie entirely after the observed windows. Split by participant where recordings overlap, fit transforms inside each training fold, and check exact origins for multi-step tasks. Avoid a bidirectional encoder for online per-step predictions. A held-out test period must never participate in search.

### Why did MEALPY stop in the middle of a generation?

An evaluation or wall-time budget can be exhausted during initialization or evolution. MetaRNN returns the best completed objective call. A run with no completed calls raises an error. Check the fitted histories. Increase the budget beyond the initial population to observe actual updates. MEALPY 3.1 can emit its own progress bar when console logging is off.

### Why is my score undefined?

One sample cannot support R². A one-class validation set cannot support ROC-AUC. Ratios can be undefined at zero. Choose a meaningful metric, fix the split or supply explicit PerMetrics options. For custom objectives set a direction. Higher sklearn scorer values are always preferred.

### How do I control memory?

Use a smaller hidden state, fewer layers or a narrower head. A full search stores a population of vectors. Functional batching and candidate-local refinement add memory. The dimensionality guard rejects full searches instead of changing them implicitly. Choose partial weights or a subspace explicitly. A large ESN has dense reservoir storage. Its spectral decomposition may dominate fitting.

### Why is MPS or CUDA unavailable?

Check `metarnn.runtime.environment()` and the installed PyTorch build. PyTorch 2.3 MPS is excluded because an older native operator aborted during validation. Choose CPU or upgrade. MPS receives float32 network inputs. Mixed precision requires CUDA. Unavailable torch operators raise errors. Try the same seeded workload on CPU to isolate backend issues.

### Can I load a third-party model file?

Only load artifacts you trust. MetaRNN's joblib persistence is pickle-based. Prefer reviewing plain JSON manifests for unfamiliar experiments. Match package versions before restoring a trusted model. Re-register custom architectures and use importable callables.

### How do I report a problem?

Provide versions, seed, device, estimator parameters, data shapes, the full traceback and a small synthetic reproducer. See [device support](index.md#devices) for tested configurations and hardware limitations.
