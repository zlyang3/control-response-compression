# Inputs and evaluation

## GaussianAvatars replay

All four files in `examples/gaussianavatars/` contain numerical records from the GaussianAvatars facial-animation experiments. Identity labels match the source workbooks.

| File | Contents |
|---|---|
| `calibration.json` | Three calibration identities. Each attribute group contains six runs with the random seed, sign, realised perturbation norm and S, Sw and R errors. |
| `nominal_costs.json` | Seven test identities. For each candidate depth, the measured L2 quantisation error of each static group for GSCodec-based encoding. |
| `draco_costs.json` | The same seven identities. Each has a fixed overhead in bytes, measured stream sizes (`prices`) and L2 errors (`errors`) by depth and group. Position is always encoded at 16 bits. |
| `reference_allocations.csv` | One row for each encoder, identity, reference depth and criterion. Columns give the budget and unit, six selected depths, actual file size in bytes, image MAE and response MAE. The solver has no access to these outcomes during selection. |

Position (`xyz`), constant colour (`features_dc`), higher-order colour (`features_rest`), opacity, scale (`scaling`) and rotation have 3, 3, 45, 1, 3 and 4 channels, respectively. The GSCodec-based budget is 59 times the reference depth in bits per Gaussian (`bpg`). Each Draco limit (`B`) is the total size of the reference streams plus the fixed payload for mesh bindings, identity and control data. The nominal budget and the delivered size use different units.

The calibration frames are 21, 41, 61 and 81, with 21 as the anchor. S weights the four images equally. Sw weights the anchor by 1/2 and each other image by 1/6. R measures the error in each signed change from the anchor. Evaluation uses frames 1, 13, 33, 73 and 113 at yaw angles of 0°, ±0.5° and ±1°. Only expression and jaw pose vary within each view. The image MAE averages all five frames equally. The response MAE averages four changes from frame 1. Both metrics average across views.

The commands below describe how to use the same routines with independent data.

## 1. Calibration

For static groups call `encore.sensitivity.calibrate` as in `demo.py`. Supply stored floating-point attribute arrays keyed by group, a consistent group order, a domain from `encore.domains.DOMAINS` and the measured reference quantisation-error norm of each group. Pass a callback that replaces **only** the named group and renders the same calibration controls as the teacher. Perturbed data are supplied in storage coordinates. A minimal callback is:

```python
from encore import metrics, sensitivity
from encore.domains import DOMAINS

# render, controls, pairs, attributes and ref_error come from the asset adapter.
teacher = render(attributes, controls)
def measure(group, changed):
    images = render({**attributes, group: changed}, controls)
    return metrics.paired_scores(images, teacher, pairs)

runs = sensitivity.calibrate(
    list(attributes), attributes, DOMAINS["gaussianavatars"], ref_error,
    [3001, 3002, 3003], measure, {"S": "S", "R": "R"})
```

Use nonzero reference errors. Each positive and negative random-sign perturbation is normalised by the norm actually realised after conversion back into the measurement domain. Average the six ratios per group, then average over calibration assets with `shared`. Exclude the evaluation asset. Retain the same sensitivities when changing encoder; remeasure errors and storage costs.

For joint HRAvatar allocation, use `deformation_sensitivity` on fields individually round-tripped at 8 bits. Its callback returns a scalar response MAE. Combine those values with the static sensitivities by asset, and use `joint_shared` with static 11-bit and deformation 8-bit reference errors. This step requires the actual decoded fields; the functions do not generate FLAME motion.

**Offline replay.** The JSON schema in `examples/synthetic/runs.json` is asset → group → list of runs. Each run includes its positive `realized` norm and a `metrics` mapping of scalar MAEs. Keep the same group and metric names across assets. The output is signal → group → shared sensitivity. For an allocation, copy one signal's group mapping to `weights`.

## 2. Allocation

For each candidate depth, round-trip the relevant group through the intended encoder. Use `domain.err(group, decoded, original)` to measure the L2 error. For parameter guidance use `domain.pnorm` instead, with all weights set to one. Image and response guidance differ in the weights, not in the code stream or test metric.

- Nominal: `examples/synthetic/nominal.json`. Supply integer channel counts, a positive integer `bits_per_gaussian`, and an error mapping indexed first by depth, then by group. The constraint is an equality. The Python API for `allocation.allocate` expects the transposed, already weighted costs.
- Delivery: `examples/synthetic/bytes.json`. Supply measured bytes per group at each depth, `byte_cap`, fixed `overhead` counted once, and optional `fixed` depths. Fixed fields still incur their own prices. List each priced group in the first price row. The solver reads the cost and error of a pinned group only at its fixed depth. The CLI assumes additive costs. With variable headers, pass a full-file measurement callback as `delivery.select(states, cap, measure=...)` and verify the actual selected size. This does not optimise arbitrary jointly compressed streams.
- The paper uses 6–16 bits for adjustable static groups in the nominal and Draco allocation comparisons. Draco positions are pinned to 16 bits. The smaller JSON examples illustrate the format only. Nominal-rate equality does not imply identical delivered files.

The allocation criterion predicts distortion. It is never substituted for measured response MAE.

## 3. Evaluation

Use aligned, unclipped floating-point RGB arrays with controls on the first axis, e.g. [control, view, height, width, 3]. For viewpoint changes, make camera the first axis and hold the other conditions fixed. Use the same ordering, units, controls and resolution in both arrays. Do not use display images, unsigned error maps or pre-averaged MAEs. Pairs are zero-based array indices, not frame numbers.

- `image_mae` (S): each input image once.
- `endpoint_image_mae` (Sw): equal weight per pair and half a pair's weight per endpoint. A repeated anchor gets half the total weight in an anchor-to-many comparison. This optional diagnostic differs from uniform image weighting. For source-to-new-light pairs it is the mean of source and changed-light image errors.
- `response_mae` (R): for each pair (i,j), compute (decoded[j] − decoded[i]) − (teacher[j] − teacher[i]); take absolute values before averaging. The cancellation identity with unweighted image MAE requires equal endpoint incidences.

For example, with four images ordered by expression then light, use 0:1 2:3 for relighting and 0:2 1:3 for expression. Use the same decoded file and the same teacher throughout a comparison. `expression_score` uses anchor-first sequences per yaw (include yaw 0 for a multiview dictionary); `relighting_score` accepts dictionaries keyed by original and each new light; `hravatar_multiview` reads the render layout documented in `metrics.py`.

## 4. What requires external software

Full reproduction requires the research data, fitted models, camera and control records, original renderer builds and codec adapters. Obtain these separately under their respective terms. The supplied Python does not train or load these models.

- Avatars: INSTA inputs, HRAvatar or GaussianAvatars, applicable FLAME resources, and a compatible GPU rendering environment. HRAvatar uses relighting for the encoder comparison but expression-specific calibration for its animation ablation.
- Scenes: R3DG, Synthetic4Relight and NeRF-Synthetic scenes, linear HDR environment maps and visibility tracing. Hold visibility fixed during calibration and recompute it from decoded geometry for evaluation. The scoring code consumes the resulting arrays, not ray-tracing inputs.
- File generation requires the corresponding GSCodec Studio scalar quantiser and PNG writer or Draco and the representation-specific side streams. External comparisons additionally require the adapted external encoders, decoders and their delivery overheads. The synthetic bit packer is not a substitute for those adapters.
