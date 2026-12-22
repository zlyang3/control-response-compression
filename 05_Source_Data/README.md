# ENCORE source data

**Coding for control responses in 3D Gaussian models**

The nine Excel workbooks contain the numerical data for Figs. 1–5, Table 1, Extended Data Figs. 1–2 and Supplementary Tables 1–3. Each worksheet begins with field names. The tables include individual measurements where available and summary statistics for the corresponding panels. Illustration, rendering and error-map panels are represented by their numerical measurements where applicable. The workbooks do not contain image tensors, third-party datasets or model weights.

## Recalculate key results

Keep the nine workbooks and `reproduce.py` in the same directory. Run the following command there with Python 3.11 and NumPy 1.26.4.

```sh
python -B reproduce.py
```

The script reads the supplied Excel files directly. It checks the calibration sensitivities, file rankings, paired gains and selected group estimates against the recorded values. It recomputes Fig. 5d recovery from per-identity errors and checks the 95% bootstrap intervals for Figs. 3a,b and 5a, Table 1, Supplementary Table 2 and Extended Data Fig. 2. It runs on a CPU and leaves the files unchanged. The [reviewer code](../06_Review_Code/README.md) also reproduces the GaussianAvatars bit allocations for Fig. 5 and Supplementary Table 2 from measured calibration and cost data.

## Interpretation

Mean absolute error (MAE) compares rendered images or signed RGB changes with the corresponding uncompressed output. Unless indicated otherwise, a reduction is 100 × (1 − test MAE / reference MAE). A value of 20 in a column labelled (%) means 20%. Positive values favour the test method. For Fig. 5d, percentages describe the fraction of the response gain recovered in an intervention.

Paired percentages are averaged first across budgets within an identity or scene and then across assets with equal weight. Computing a ratio of pooled MAEs generally gives a different result. Confidence intervals use bootstrap resampling of whole assets. A blank indicates a missing measurement or an untested control. A measured zero remains numeric. File sizes in MB use 1,000,000 bytes. HRAvatar and GaussianAvatars denote avatar representations. R3DG denotes Relightable 3D Gaussians.

For Fig. 2b and Extended Data Fig. 1, average the response MAEs for each file before taking their ratio. For Fig. 2c, compare the two files separately for each light and for the signed change. The observation sheets include the repeated endpoints needed to reconstruct the comparisons. A change error cannot be inferred by subtracting two image MAEs.

Fig. 5a and Supplementary Table 2a share the same paired data and bootstrap draws. For Fig. 5d, average each file's response MAE over the seven identities at a given budget. With I, R and M denoting those means for image guidance, response guidance and the intervention, the fraction recovered in percent is 100 × (I − M) / (I − R).

## Reproducing confidence intervals in Fig. 3 and Table 1

For each comparison, average paired percentage reductions over budgets within each asset and sort the asset means by identity or scene name. Resample whole assets with replacement, keeping the original number of assets in each draw. The limits are the 2.5th and 97.5th percentiles of the bootstrap means. The script uses NumPy's `default_rng` with the following settings.

- **Fig. 3a, avatars.** Use one random stream seeded with 0 for HRAvatar relighting, HRAvatar animation and GaussianAvatars animation, in that order. Each control uses four consecutive blocks of 20,000 draws over seven identities. The first two blocks correspond to uniform precision (U) and parameter guidance (P). The other two belong to auxiliary comparisons. The script advances past these blocks to reproduce the original draw sequence without using any auxiliary measurements.
- **Fig. 3b, avatars.** Restart with seed 42 for each comparison and use 20,000 draws.
- **Fig. 3a,b, R3DG.** Restart with seed 20261209 for each comparison and use 20,000 draws.
- **Table 1.** Restart with seed 20261215 for each comparison and use 50,000 draws. The script checks both Controls and Reported estimates.

## Workbook contents

### [Source_Data_Fig1.xlsx](Source_Data_Fig1.xlsx)

- **1b Synthetic example** (3 rows). Analytical sphere on a 440 × 440 grid. Errors use pixels inside the sphere. Image MAE averages two lights. A common offset cancels in the response.
- **1c Sensitivity** (7 rows). Relighting sensitivity averages six perturbations per identity, then three calibration identities with equal weight.
- **1c Trials** (126 rows). Each trial measures the change in relighting response across the full images. Sensitivity equals response MAE divided by the perturbation norm.

### [Source_Data_Fig2.xlsx](Source_Data_Fig2.xlsx)

In **2b Rankings** and **ED1 Rankings**, each entry in **L bit depths** and **E bit depths** lists bits per channel in this order: position (xyz), rotation, scale, opacity, albedo, roughness and reflectance. The corresponding channel counts are 3, 4, 3, 1, 3, 1 and 1. Multiply each depth by its channel count and sum to recover the static bits per Gaussian.

- **2b Rankings** (7 rows). L denotes relighting guidance and E denotes expression guidance. Positive reductions favour L. The middle budget uses 176 static bits per Gaussian. A reversal means L wins relighting and E wins animation.
- **2b Viewpoints** (35 rows). Yaw in degrees. L denotes relighting guidance and E expression guidance. The last column converts the animation gain to the plotted L versus E direction. Compute gains from the mean MAEs at each yaw. For the overall ranking, average MAEs across views before computing gains.
- **2c Pairs** (25 rows). Identity 5 at 176 static bits per Gaussian. Light A is quadrangle_cloudy and light B is story_studio_01. Each reduction is 100 times (1 minus the MAE of file L divided by that of file I). File L uses relighting guidance and file I uses image guidance. The pair at +10 degrees and frame 211 is enlarged in Fig. 2d.
- **2d Regions** (4 rows). Pixel coordinates describe the full image or the enlarged detail. All errors are unscaled MAEs.
- **2b Observations** (1225 rows). Unscaled full-image MAEs for the relighting-guided file (L) and expression-guided file (E). Each identity, budget and view has 10 single images, 5 relighting pairs and 20 animation pairs. The second endpoint is blank for single images. Pair errors measure signed RGB changes before taking absolute values. Rows can share images and are not independent replicates.

### [Source_Data_Fig3.xlsx](Source_Data_Fig3.xlsx)

- **3ab Asset means** (116 rows). P denotes parameter guidance, U uniform precision and fixed the Draco baseline. The last three columns report the group mean and its 95% bootstrap interval.
- **3c Scene errors** (4 rows). Jugs scene. R denotes response guidance and P parameter guidance. The error map and the independent evaluation use the same view and light.
- **3c Avatar errors** (8 rows). Each row describes one frontal-view error map at the middle budget. The state labels identify the two original render keys. P denotes parameter guidance and R denotes ENCORE. Each pixel is the mean absolute RGB error in the signed change. The worksheet reconstructs the full 512 × 512 map mean by weighting the means inside and outside the displayed crop by their pixel counts. The script compares this value with the archived full-frame MAE and reports reductions for all three examples in Fig. 3c. These single-edit values are separate from the asset means in Fig. 3a,b.

  The HRAvatar crop starts at pixel (0, 26) and spans 380 × 438 pixels. The GaussianAvatars crop starts at (64, 6) and spans 374 × 404 pixels. Coordinates start at zero in the top left and give the column first. All measurements precede display scaling and colour mapping.
- **3ab Pairs** (348 rows). Three budget levels per asset. The GSCodec-based encoder uses nominal bits per Gaussian (bpg). Draco uses the full file size limit in bytes (B). For R3DG this includes 6,272 bytes of shared environment data per file, as in Supplementary Table 2. Both references use the same limit for each scene and depth. R3DG uses the recomputed visibility results.

### [Source_Data_Fig4.xlsx](Source_Data_Fig4.xlsx)

- **4ab Curves** (28 rows). Mean file sizes and response errors for seven HRAvatar identities. Fixed GSCodec files set the size limits for the ENCORE curves.
- **4c Identities** (21 rows). Each percentage averages seven paired reductions for the same identity and reference.
- **4c Pairs** (147 rows). Each reference file sets a byte limit. Positive gains indicate lower response MAE for ENCORE. FC-GS denotes FCGS.

### [Source_Data_Fig5.xlsx](Source_Data_Fig5.xlsx)

- **5a Calibration** (8 rows). The eight response estimates and 95% confidence intervals use the paired errors, seeds and draw counts in Supplementary Table 2a. Resample whole assets after averaging over budgets.
- **5bc Attributes** (13 rows). Positive changes indicate more bits under response guidance. The final column reports percentage points of the static budget.
- **5c Medians** (6 rows). Median fraction of the static budget reassigned across seven identities.
- **5c Reassignment** (42 rows). Signed changes in bits per Gaussian. The last column sums positive changes within each identity. Zero means no change.
- **5d Interventions** (4 rows). Percentage of the animation gain recovered at 472, 590 and 708 static bits per Gaussian. Average MAEs across identities first. Allowing additional storage can yield recovery above 100%.
- **5d Paired errors** (21 rows). GaussianAvatars with GSCodec-based encoding. Each row gives animation response MAEs for the image-guided and response-guided files and four interventions. Extra bits per Gaussian are relative to image guidance. Geometry and opacity includes position, rotation, scale and opacity. The constant-colour control has a 16-bit ceiling.

### [Source_Data_Table1.xlsx](Source_Data_Table1.xlsx)

- **Reported estimates** (9 rows). Mean file sizes at first delivery and paired reductions in response MAE. Blank cells mark untested controls. Confidence limits are in percent.
- **Controls** (21 rows). The mean reduction averages paired reductions. MAEs on this sheet use the scale shown in the headings. The two pair sheets report unscaled MAEs.
- **Relighting and animation** (300 rows). Each row compares ENCORE with one reference under the same file size limit. Reference and ENCORE errors are response MAEs.
- **Viewpoint pairs** (195 rows). The camera moves while the other controls remain fixed. Different representations use different yaw ranges as described in Methods.

### [Source_Data_Extended_Data_Fig1.xlsx](Source_Data_Extended_Data_Fig1.xlsx)

- **ED1 Rankings** (28 rows). L denotes relighting guidance and E denotes expression guidance. Positive reductions favour L. The 152-bit budget was exploratory. The two bit-depth columns follow the attribute order given for 2b Rankings above.
- **ED1 Viewpoints** (140 rows). Yaw in degrees. L denotes relighting guidance and E expression guidance. The last column converts the animation gain to the plotted L versus E direction. Compute gains from the mean MAEs at each yaw. For the overall ranking, average MAEs across views before computing gains.
- **ED1 Observations** (4900 rows). Unscaled full-image MAEs for the relighting-guided file (L) and expression-guided file (E). Each identity, budget and view has 10 single images, 5 relighting pairs and 20 animation pairs. The second endpoint is blank for single images. Pair errors measure signed RGB changes before taking absolute values. Rows can share images and are not independent replicates.

### [Source_Data_Extended_Data_Fig2.xlsx](Source_Data_Extended_Data_Fig2.xlsx)

- **ED2 Delivery** (9 rows). The decoder cost applies to one asset, eight assets or a cached decoder. Each asset has three settings. Positive reductions favour ENCORE.
- **ED2 Pairs** (189 rows). Charged bytes and response MAE under each deployment scenario. Each rate corresponds to one reference file per identity and control.

### [Source_Data_Supplementary_Tables.xlsx](Source_Data_Supplementary_Tables.xlsx)

- **S1 Settings** (10 rows). Each reference sets the byte limit at first delivery. Sizes are decimal MB. Bit depths apply per channel. The parameter λ selects the FCGS checkpoint.
- **Note 3 L-GSC preset 2** (7 rows). Each GaussianAvatars identity has its own L-GSC file size limit. The 6-bit file uses 16-bit positions and 6 bits for each other static attribute. Only three identities fit at this setting. For these identities the ENCORE columns report the selected files and the reduction in animation response MAE relative to L-GSC. The other four rows retain their L-GSC measurements and have blank ENCORE and reduction cells. The script averages each method's MAE over the same three matched identities. Table 1 uses presets 0 and 1 only.
- **S2 Fidelity** (10 rows). Panel a uses the original image baseline. Panel b matches calibration endpoint weights. Image and response estimates use the same paired files and bootstrap samples within each row.
- **S2 Paired errors** (216 rows). R denotes response guidance and I image guidance. Budgets are full file limits in bytes (B) or nominal bits per Gaussian (bpg). A value of 1 indicates identical allocations. For relighting, image MAE gives equal weight to the original light and the mean over new lights. Columns R–U report both terms for each method and are blank for animation. For Supplementary Note 4, select HRAvatar relighting with GSCodec in panel a. Count pairs where response MAE is lower with R than with I while both image terms are higher with R.
- **S3 Colour allocation** (7 rows). GaussianAvatars with the GSCodec-based encoder. Bits per Gaussian freed from higher-order colour are identical across the three budgets (472, 590 and 708 bits per Gaussian). Net increases for geometry and opacity sum the changes for position, rotation, scale and opacity in Fig. 5c. Gains compare animation response MAE with image guidance in Supplementary Table 2a.
- **S2 Shared identities** (5 rows). Supplementary Note 4 compares the five test identities shared by GaussianAvatars and HRAvatar. Each entry is the mean percentage reduction in animation response MAE with response guidance relative to image guidance over three budgets, including ties. The formulas use panel a of S2 Paired errors. Compare the two representations within each row for each encoder, then average each column over the five identities. GSCodec denotes the GSCodec-based encoder.

