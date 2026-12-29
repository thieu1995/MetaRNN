# Architectures, equations and references

Each block accepts batch-first input and returns a sequence. Widths are per direction. A stack consumes concatenated forward and reversed outputs at each layer. Reversal operates only on valid prefixes. Optional projected residuals, channel-wise layer normalization and dropout follow each recurrent block. Last pooling uses the final valid forward state and the backward state at time zero. Mean, max and learned scalar attention exclude padding. Sequence pooling keeps all times. Spatial pooling averages height and width after recurrence unless spatial output is requested.

| ID | Constructor stem | Architecture key | Implementation |
|---|---|---|---|
| A01 | Rnn | rnn | torch.nn.RNN, tanh or ReLU |
| A02 | Lstm | lstm | torch.nn.LSTM |
| A03 | Gru | gru | torch.nn.GRU |
| A04 | BiRnn | birnn | Two RNN directions |
| A05 | BiLstm | bilstm | Two LSTM directions |
| A06 | BiGru | bigru | Two GRU directions |
| A07 | StackedRnn | stackedrnn | At least two RNN layers |
| A08 | ConvLstm | convlstm | Spatial gates with peepholes |
| A09 | Esn | esn | Fixed leaky reservoir |
| A10 | IndRnn | indrnn | Independent recurrent coordinates |
| A11 | MinimalRnn | minimalrnn | Gated latent representation |
| A12 | XLstm | xlstm | Stabilized sLSTM or mLSTM |
| A13 | MinLstm | minlstm | Normalized input and forget gates |
| A14 | MinGru | mingru | Input-only update gate |

Native references include [Elman, 1990](https://doi.org/10.1207/s15516709cog1402_1), [Hochreiter and Schmidhuber, 1997](https://doi.org/10.1162/neco.1997.9.8.1735), [Cho et al., 2014](https://arxiv.org/abs/1406.1078) and [Schuster and Paliwal, 1997](https://doi.org/10.1109/78.650093). Native GRU uses the [PyTorch candidate-gate convention](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html). Initial states are zero by default. Native layers optionally learn a shared initial state per direction including both LSTM states. Pass `architecture_options={"activation": "relu"}` for a vanilla RNN. A list of option dictionaries supplies different settings to each layer.

## Custom recurrences

Below, σ is logistic, products are pointwise unless indicated, primes denote previous states, and affine maps include optional bias. Dimensions remain unflattened throughout recurrence.

### ConvLSTM

[Shi et al., 2015, equation 3](https://arxiv.org/abs/1506.04214). One convolution of the channel concatenation of x and h′ produces preactivations I, F, Z, O. Define i = σ(I + pᵢ c′), f = σ(F + p_f c′), c = f c′ + i tanh(Z) and h = σ(O + pₒ c) tanh(c). The three peephole coefficients per channel broadcast across the grid. Set `peepholes=False` to freeze them at zero. An odd `kernel_size` preserves resolution with symmetric zero padding. Only spatial layers can be stacked together. With `spatial_output=True` a shared linear head at each site predicts channels. Spatial output applies to regression.

### ESN

[Jaeger, 2001, corrected report](https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf). Sample input and reservoir weights uniformly, mask recurrent entries independently with probability `sparsity`, then multiply the reservoir by the requested spectral radius divided by its largest eigenvalue magnitude. If the sampled radius vanishes, insert a self-loop before rescaling. The realized zero fraction therefore varies, especially in very small networks. Spectral radius alone does not certify the echo state property. Dense eigendecomposition is cubic in width.

With leak a, the update is h = (1 − a) h′ + a tanh(Wx + Rh′ + b). W, R and b are buffers. Options include `input_scale`, `leak`, `sparsity`, `spectral_radius` and `washout`. Each independent sample starts a new reservoir. Burn-in states influence later states but are omitted from pooling, sequence losses and scoring. Nonzero washout is unsupported in a bidirectional reservoir. Every sample must extend past burn-in.

Gradient and direct weight methods train eligible projections and the readout. Ridge requires a fixed encoder and affine head. It solves the regularized normal equations in float64 with an unpenalized intercept. Zero penalty uses least squares. A binary logit and each multilabel logit use signed targets (−1, +1). Multiclass and two-logit binary tasks use one-hot codes. Ridge uses unweighted least squares and rejects custom losses and class weights. Probabilities from ridge scores are uncalibrated.

### IndRNN and MinimalRNN

[Li et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Li_Independently_Recurrent_Neural_CVPR_2018_paper.html) and [extended derivation](https://arxiv.org/abs/1910.06251). IndRNN computes h = φ(Wx + b + u h′), with a separate scalar u per unit. The effective u is clipped to ±`limit` in the forward pass. Choose ReLU or tanh. The effective forward constraint can give zero parameter gradients outside the interval.

[Chen, 2017, equation 3](https://arxiv.org/abs/1711.06788). MinimalRNN first maps the input to z = tanh(Wx + b). Its update u = σ(U[h′, z] + d) mixes h = u h′ + (1 − u) z. Both cells support `recurrent_dropout` on the previous state used by the recurrent map. Masks are sampled per step.

### Extended LSTM

[Beck et al., 2024, equations 8–27](https://arxiv.org/abs/2405.04517). Each layer has **one head**. Use `architecture_options={"kind": "m"}` or `num_layers=3, architecture_options={"blocks": ["s", "m", "m"]}`. For a homogeneous xLSTM stack the pattern sets a minimum depth, so a two-entry pattern builds both layers even when `num_layers` defaults to one. A shorter pattern cycles over layers. The default is sLSTM.

* For sLSTM the input and previous output drive the candidate and gates. An exponential input gate i and sigmoid forget gate f update c = f c′ + i tanh(z) and n = f n′ + i. The output is σ(o)c/n. Dense recurrent maps mix the head's scalar memories.
* For mLSTM the input generates queries q, keys k scaled by 1/√d, values v, scalar i and f, and output gate logits o. The outer product updates C = f C′ + i v kᵀ. The normalizer is n = f n′ + i k. Read h = σ(o) Cq / max(|nᵀq|, 1). Matrix memory requires quadratic space in hidden width.
* Both use the running maximum m = max(log(f) + m′, log(i)). The effective gates are exp(log(f) + m′ − m) and exp(log(i) − m). Both log scales start at negative infinity. For mLSTM let b = max(m, 0). Multiply both Cq and nᵀq of the normalized memory by exp(m − b) at readout and replace the unit denominator floor by exp(−b), floored at the smallest normal representable value. The stored state stays normalized even if an initially tiny update underflows at readout. Sharing b across both factors also preserves the derivative at m = 0. The alternative `forget="exp"` selects an exponential forget gate.

This implementation covers the cell equations with the common MetaRNN stack. It omits paper-specific up/down projections, causal convolution, multi-head grouping, gated feedforward sublayers and optimized kernels. Optional layer normalization and residuals operate after the recurrence. To independently compare float64 outputs and input gradients with [NX-AI](https://github.com/NX-AI/xlstm), install the reference into an isolated checkout directory and run the trusted comparison script.

```bash
python -m pip install --no-deps --target .cache/reference xlstm==2.0.6
python scripts/check_xlstm.py
```

The comparison shares projections, reorders sLSTM gates, and sets the upstream parallel mLSTM denominator epsilon to zero to match the equations. It compares cells prior to outer block normalization.

### minLSTM and minGRU

[Feng et al., 2024, sections 3.1 and 3.2](https://arxiv.org/abs/2410.01201). Both use a linear candidate z from x alone. For minGRU, a = σ(I(x)). For minLSTM, a = σ(I(x)) / (σ(I(x)) + σ(F(x))). Computing the latter as σ(log σ(I) − log σ(F)) avoids dividing by two underflowed gates. Both apply h = (1 − a) h′ + a z. Execution is sequential. There is no positivity constraint or parallel log-space scan.

## Register an extension

```python
import torch.nn as nn
from metarnn import register_architecture, RecurrentRegressor


class ProjectedGRU(nn.Module):
    def __init__(self, width, size, bias=True):
        super().__init__()
        self.projection = nn.Linear(width, size, bias=bias)
        self.cell = nn.GRU(size, size, batch_first=True, bias=bias)

    def forward(self, x):
        return self.cell(self.projection(x))[0]


register_architecture("projected_gru", ProjectedGRU)
estimator = RecurrentRegressor(architecture="projected_gru", hidden_size=8)
```

Register once per interpreter, including before loading saved estimators. Return a causal rank-three sequence of the requested width. Architecture search uses a meta-device construction pass, so custom constructors must avoid reading tensor values. Keep evaluation free of mutations and shared caches. Native PyTorch layers can use the ordinary sequential, bidirectional and stacked configurations without registration.
