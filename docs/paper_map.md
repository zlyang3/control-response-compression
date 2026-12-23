# Manuscript figures and tables

The [source data guide](../05_Source_Data/README.md) describes the columns, units and averaging rules. Run `python -B 05_Source_Data/reproduce.py` from the repository root to check the numerical results. The workbooks contain measurements and summary statistics. The script does not regenerate the rendered images.

| Manuscript item | Data | What to inspect |
| --- | --- | --- |
| Fig. 1 | [Calibration](../05_Source_Data/Source_Data_Fig1.xlsx) | Synthetic example and sensitivity measurements for HRAvatar relighting |
| Fig. 2 | [File rankings](../05_Source_Data/Source_Data_Fig2.xlsx) | Common images, different pairings and the lighting pair in panel d |
| Fig. 3 | [Encoder transfer](../05_Source_Data/Source_Data_Fig3.xlsx) | Nominal bit budgets for GSCodec-based encoding and complete file limits for Draco. R3DG includes 6,272 bytes of environment data per file. The two 3c worksheets cover all twelve example maps. |
| Fig. 4 | [Two controls](../05_Source_Data/Source_Data_Fig4.xlsx) | Relighting and facial animation on the same HRAvatar files |
| Fig. 5 | [Calibration and bit allocation](../05_Source_Data/Source_Data_Fig5.xlsx) | Relative sensitivities, budget shifts and interventions with extra storage |
| Table 1 | [Codec comparisons](../05_Source_Data/Source_Data_Table1.xlsx) | First-delivery limits and paired errors for all three controls |
| Extended Data Fig. 1 | [Rankings across budgets](../05_Source_Data/Source_Data_Extended_Data_Fig1.xlsx) | View-specific and pooled errors |
| Extended Data Fig. 2 | [Decoder costs](../05_Source_Data/Source_Data_Extended_Data_Fig2.xlsx) | First delivery, shared decoder and cached decoder |
| Supplementary Tables 1–3 and Notes 3–4 | [Settings and paired errors](../05_Source_Data/Source_Data_Supplementary_Tables.xlsx) | L-GSC preset 2 for the three matched identities, original and changed lighting, endpoint weights, five shared test identities and colour allocation |

For Fig. 5a–c and Supplementary Table 2, [the GaussianAvatars replay](../06_Review_Code/reproduce_ga.py) independently selects bit depths from the [calibration and cost data](../06_Review_Code/examples/gaussianavatars). The [validation notes](../06_Review_Code/VALIDATION.md) explain which outputs use archived render measurements.

## Supplementary Algorithm 1

The algorithm on page S3 separates calibration from bit allocation. When switching encoders, keep the sensitivities from line 10 and supply the new encoder's errors and storage costs in line 12.

| Lines | Operation | Implementation |
| --- | --- | --- |
| 1–10 | Calibrate response sensitivities | [domains.py](../06_Review_Code/encore/domains.py) defines the attribute coordinates. [metrics.py](../06_Review_Code/encore/metrics.py) compares signed changes between paired renders. [sensitivity.py](../06_Review_Code/encore/sensitivity.py) normalises errors by the realised perturbation norms and pools sensitivities across assets. For joint static and deformation allocation, `joint_shared` applies the normalisation in line 8. |
| 11–17 | Select bit depths | [allocation.py](../06_Review_Code/encore/allocation.py) uses an exact bit budget per Gaussian. [delivery.py](../06_Review_Code/encore/delivery.py) keeps the best allocations under measured byte limits. Both solvers retain the selected depths with each state, so line 17 requires no separate traceback pass. |
| 18–20 | Encode the asset and check the file size | The [external encoder](../06_Review_Code/INPUTS.md#4-what-requires-external-software) writes the file. For variable headers, pass a callback that measures the complete file to `delivery.select(states, cap, measure=...)`. If the file exceeds the cap, the solver tightens the limit and selects again. |

The [GaussianAvatars replay](../06_Review_Code/reproduce_ga.py) uses recorded perturbation trials and encoder measurements to recompute sensitivities and bit depths. It evaluates the allocations using archived render errors. See the [review guide](../06_Review_Code/README.md#connections-to-the-paper) for the input files and expected comparisons.

## Earlier experiment map

The following table refers to the [archived experiment guide](../README_experiments.md) and its earlier figure numbering.

Experiments write one folder per stage under `outputs/`. The folder names below are the ones used for the paper.
`results/` holds the files of these folders that the paper's numbers are computed from (`results/MANIFEST.txt`), and
`bash reproduce.sh results out` recomputes every statistic, data table and data figure from them.

| Paper item | Experiment stage | Output folder | Analysis |
|---|---|---|---|
| Fig. 1b, Fig. 2, Extended Data Figs. 1 and 4 (examples) | qualitative renders | `qualitative_fig_20261119/` | renders of the trained assets, not in `results/` |
| Fig. 3a, Extended Data Table 1, Supplementary Tables S2–S4 | HRAvatar 176 bits: calibration, designs, evaluation | `allocation_headroom_h2_20261118/hravatar/{sens,eval}` | `analysis/collect.py` → `analysis/paper_statistics.py` |
| | HRAvatar 144 / 152 / 208 bits | `rate_tiers_h3_20261118/hravatar` | same |
| | GaussianAvatars 590 / 708 bits | `allocation_headroom_h2_20261118/ga/{sens,eval}` | same |
| | GaussianAvatars 472 / 496 bits | `rate_tiers_h3_20261118/ga` | same |
| | P_L1 at HRAvatar 176 and GaussianAvatars 590 / 708 bits (added after the first stage; uniform bits re-run and identical to the stored results) | `pl1_fill_20261122/` | `experiments/pl1_fill.py`; same |
| | R3DG, stored-tensor groups, all rates | `r3dg_allocation_h4b_20261119/{sens,eval}` | same |
| Fig. 3b (headroom) | local search on three HRAvatar identities | `allocation_headroom_h2_20261118/hravatar/oracle` | `figures/fig3_allocation.py` (`analysis_oracle.json`) |
| Fig. 4a,b | as Fig. 3a | | `analysis/paper_statistics.py` (`r_vs_s`, `shared_cost`) |
| Fig. 4c | S$_2$ and expression follow-ups | `both_controls_20261123/`, `hr_expression_rates_20261123/` | `analysis/both_controls_stats.py`, `analysis/expression_followup_stats.py` → `figures/fig4_signal.py` |
| Extended Data Figs. 2, 3, 5, 6 (storage, viewpoint, sensitivities, schedules); Supplementary Tables S5–S8 | calibration and design stages | `.../sens`, `.../eval/*/design.json` | `figures/ed_data_figs.py`, `tables/supplement_tables.py` |
| Fig. 5a,b | GSCodec designs at 144 / 176 / 208 bits (dynamic 8 / 10 / 12 bits) and FC-GS at the same three levels | `fcgs_placement_h5_20261118/hravatar`, `hr_fcgs_multiview_mid_20261112`, `hr_fcgs_endpoints_20261112` | `experiments/hravatar.py evaluate --rate t144 --dynamic-bits 8` etc.; `experiments/fcgs.py evaluate --level low|middle|high`; `analysis/collect.py` (`fcgs.csv`) → `figures/fig5_rates.py` |
| Fig. 5c | codec-heuristic rate (152 / 496 / 552 bits) | `rate_tiers_h3_*`, `r3dg_allocation_h4b_*` (`bH`) | `analysis/paper_statistics.py` (`heuristic`) |
| Fig. 6 | R3DG designs at the three uniform-budget rates and at the default rule, stored-tensor groups | `r3dg_allocation_h4b_20261119` | `analysis/collect.py` → `figures/fig6_r3dg.py` |
| Supplementary Fig. S1a,b | R3DG under one merged and stored-tensor grouping | `r3dg_allocation_h4_20261118`, `r3dg_allocation_h4b_20261119` | `figures/supp_fig1_r3dg.py` |
| Supplementary Fig. S1c, Supplementary Table S12 | re-traced visibility (three scenes, 660 bits) | `r3dg_allocation_h4_20261118/retrace` | `figures/supp_fig1_r3dg.py` |
| Supplementary Table S10 (stability) | leave-one-identity-out on calibration data | `allocation_headroom_h2_20261118/{sens,eval}` | `analysis/sensitivity_stability.py` |
| Results section 2, Supplementary Section S4 and Table S9 (image error under both controls, S$_2$) | S$_2$ schedules from the stored calibration runs; HRAvatar schedules all coincide with evaluated ones, R3DG new schedules rendered with stored visibility (uniform bits re-run, identical) | `both_controls_20261123/` | `experiments/both_controls_image.py` → `analysis/both_controls_stats.py` |
| Results section 2 and Supplementary Section S4 (expression follow-ups: HRAvatar expression-response design against the image design at 144 / 176 / 208 bits; GaussianAvatars geometry swap at 472 / 590 / 708 bits) | Rx schedules solved from the stored sensitivities and error tables, S and R schedules asserted equal to the stored ones; swap variants of the stored shared S and R schedules; stored S re-rendered as a back-end check (identical in all 35 units) | `hr_expression_rates_20261123/`, `geometry_swap_20261123/`, 176 bits from `allocation_headroom_h2_20261118/hravatar` | `experiments/hr_expression_rates.py`, `experiments/geometry_swap.py --rate b8|b10|b12` → `analysis/expression_followup_stats.py` → `tables/expression_followup_tables.py` (Supplementary Tables hr-expression and geometry-swap) |
| Results section 4, Supplementary S4 (predicted disagreement between the signals) | calibration and design stages | `.../eval/*/design.json`, `r3dg_allocation_h4b_*/sens/*/table.json` | `analysis/signal_disagreement.py` (with `analysis/collect.py` output for the measured counterpart) |
| Extended Data Fig. 7 (multi-control) | HRAvatar 176 bits: R and X with the 176-bit stage, M with mixed sensitivities | `allocation_headroom_h2_20261118/hravatar/eval`, `multicontrol_h6_20261118/hravatar` | `figures/ed_multi_control.py` |
| Extended Data Table 3 (LPIPS) | rendered with the rate stages | `rate_tiers_h3_*`, `r3dg_allocation_h4b_*` | `tables/supplement_tables.py` |
| Supplementary Table S13 (comparisons by rate group) | all rate stages, LPIPS from the rate stages | as above | `tables/rate_groups.py` |
| Supplementary Table S11 (R3DG test PSNR) | teacher training | not in `results/` | `preprocessing/README.md` |
| Extended Data Table 2 (FC-GS checkpoint) | FC-GS checkpoint sweep on development identities, 12-bit sidecars | `hr_fcgs_native_development_20261112` | `experiments/fcgs.py sweep justin nf_02 person_0004`; `tables/fcgs_checkpoint.py` |

## Verification status

| Check | Command | Result |
|---|---|---|
| All 847 schedules and 1,064 sensitivities, three asset families | `python verify/reproduce_designs.py <outputs>` | identical |
| All 99 pooled means and intervals in Figs. 3–5 and Extended Data Table 1 | `python analysis/collect.py <outputs> coll && python analysis/paper_statistics.py coll s.json && python verify/reproduce_statistics.py s.json` | identical |
| Everything above from the archive alone | `bash reproduce.sh results out`, compared with the same run on the full outputs | identical statistics and tables; figures identical pixel for pixel |
| Supplementary Tables S2–S8, S13 and Extended Data Tables 2 and 3 against the manuscript | `reproduce.sh` output compared with the LaTeX sources | identical |
| HRAvatar calibration of nf_03 (all sensitivities) | `CRC_OUTPUTS=<tmp> python experiments/hravatar.py calibrate nf_03`, compare with stored | identical |
| HRAvatar back-end: error table and 176-bit U / R_sh evaluation of nf_03 | `python verify/rerender_hravatar.py <outputs> nf_03` | identical (0.0 relative difference) |
| GaussianAvatars back-end: 10-bit error table and 590-bit U / R_sh evaluation of nf_03 | `python verify/rerender_gaussianavatars.py <outputs> nf_03` | identical |
| R3DG back-end: error table and 660-bit U / R_sh evaluation of jugs (stored visibility) | `python verify/rerender_r3dg.py <outputs> jugs` | identical |
| FC-GS: re-encoded bitstream and Gaussian order of nf_03; low / middle / high packets decoded and rendered at five yaws | `python verify/rerender_fcgs.py <outputs> <legacy artifacts> nf_03 --encode` | bitstream identical; metrics within 2.2e-9 relative (original renders used an earlier render script) |

The driver stages map to the original output folders as follows: HRAvatar `calibrate` = `.../hravatar/sens`,
`design` + `evaluate --rate t176` = `.../hravatar/eval`, other rates = `rate_tiers_h3_20261118/hravatar`,
`--dynamic-bits 8/12` at t144/t208 = `fcgs_placement_h5_20261118`, `headroom` = `.../hravatar/oracle`,
multi-control designs `M_id`/`M_sh` = `multicontrol_h6_20261118`; GaussianAvatars likewise under `.../ga` and
`rate_tiers_h3_20261118/ga`; R3DG `--grouping stored` = `r3dg_allocation_h4b_20261119`, `--grouping merged` = `r3dg_allocation_h4_20261118`.
