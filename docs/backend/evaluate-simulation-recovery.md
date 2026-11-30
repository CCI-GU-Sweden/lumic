# Evaluate simulation recovery

A simulation gives you the true spectra and abundance maps. Compare them
with the fitted spectra and maps to measure how much of each component the
fit recovered.

Run [Estimate unknown spectra](estimate-unknown-spectra.md) through
**Refine the spectra with MCR-ALS** to create the ternary image and the
abundance estimates used here.

## Compare fitted factors with ground truth

In the simulation we know the true spectra and abundance maps.
`concentration_error_maps` matches component order and brings the factors
to the same scale before subtracting truth from the estimates.
`evaluate_factors` summarizes recovery over the pixels you pass in.
Here we use the triangle mask so empty background does not dilute the
abundance RMSE.

```python
from lumic.evaluation import concentration_error_maps, evaluate_factors

recovery_maps = concentration_error_maps(
    true_counts, spectra, refined_maps.data, refined_spectra,
)
recovery = evaluate_factors(
    image.data[inside], true_counts[inside], spectra,
    refined_maps.data[inside], refined_spectra,
)
for name, shape_error, rmse in zip(
    names, recovery.spectral_relative_l2_per_component, recovery.abundance_rmse_per_component,
):
    print(f"{name}: spectral shape distance {shape_error:.3f}, abundance RMSE {rmse:.1f} counts")
```

The spectral shape distance compares spectra after scaling each to unit L2
norm. The abundance RMSE here is in detected counts. For an individual
component, the signed map shows overestimation and underestimation, and the
absolute map also shows false positives where the true abundance is zero.
Relative abundance error is only defined where the true abundance exceeds
the threshold.

![Signed abundance error maps for EBFP2, EGFP, and mCherry inside the ternary mixture. All three maps use the same count scale centered at zero.](../assets/evaluate-ternary-recovery.png)

Red shows overestimation and blue shows underestimation. The shared color
scale makes the size of the error comparable across components.

For a separate check of how closely the model predicts the detector
signal, see [Evaluate experimental data](evaluate-results.md). The
reconstruction diagnostics there also apply to simulations.

## Eight Alexa Fluor dyes with and without references

In this simulation, eight fluorescent spokes overlap near the center of a
noisy image sampled with Lumic's approximate 32-channel LSM 980 detector.
The emission spectra come from FPbase for Alexa Fluor 405, 488, 514, 532,
546, 568, 594, and 647. Because we know the true abundance maps, we can measure
how well each fit separates the dyes and how closely it reproduces the
measured image.

| Workflow | Overall abundance-map error | Image reconstruction error |
| --- | ---: | ---: |
| Fit with exact reference spectra | 5.4% | 4.5% |
| Fit with perturbed reference spectra | 25.1% | 10.3% |
| Refine perturbed references with MCR-ALS | 23.9% | 4.3% |
| Select spectra from the image, then refine with MCR-ALS | 49.0% | 6.3% |

The errors are relative L2 distances. Abundance error compares the
recovered maps with the known maps. Reconstruction error compares the
fitted channel signal with the noisy measured image.

The exact references served as a control and allowed Lumic to fit eight
components without the convex hull, with less than 9% abundance error per
dye. To model a mismatch between separately measured references and the
spectra in a mixed sample, we shifted each reference by up to 10 nm and
changed its width by up to 10% before sampling it on the detector.
MCR-ALS improved the image reconstruction substantially, while abundance
recovery improved only slightly overall.

In the blind run, Lumic was given the expected component count and selected
its starting spectra from the same measured image using the convex hull and
`unique_profiles`. The recovered maps for Alexa Fluor 514 and 532 had the
largest abundance errors, at about 100% and 83%, respectively. Their
emission spectra overlap strongly in the detector channels. The fit still
reproduced the measured image fairly closely, illustrating why a good
reconstruction alone can hide poor separation and why reliable reference
spectra matter.
Each workflow used its own sample of pixels for refinement, and the results
describe one simulated scene and noise realization. The practical limit on
an experimental acquisition depends on the dye panel and imaging conditions.

The following scripts generate the simulated image, spectra, abundance maps,
and error reports:

- [Reference-guided evaluation](https://github.com/CCI-GU-Sweden/lumic/blob/84002ef/Python/evaluations/evaluate_alexa_reference_refinement.py)
- [Blind evaluation](https://github.com/CCI-GU-Sweden/lumic/blob/84002ef/Python/evaluations/evaluate_alexa_blind_spokes.py)

For instructions to reproduce the runs and interpret the output files, see
the [evaluation guide](https://github.com/CCI-GU-Sweden/lumic/blob/84002ef/Python/evaluations/README.md#eight-alexa-fluor-dyes-with-and-without-references).
