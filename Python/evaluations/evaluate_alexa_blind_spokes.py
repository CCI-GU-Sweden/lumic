"""Blindly estimate eight Alexa spectra from a noisy simulated spoke image.

With the same FPbase inputs, this recreates the measured image from
evaluate_alexa_reference_refinement. The blind fit receives the measured
image and the expected component count. It selects signal pixels and
constructs a hull using eight SVD
components, selects eight starting spectra with unique_profiles, and refines
those starts with MCR-ALS. The two evaluations use different samples of
signal pixels for refinement. The resulting spectra are used to unmix all pixels.

After fitting, the simulation truth is used to match components and measure
errors. The spectra figure, RGB image, abundance maps and signed error maps
show what was recovered before and after refinement. Matching is an evaluation
step using the known truth; blind fitting does not identify the dyes by name.

This is one simulated case, not a general measurement of how many dyes can be
resolved. The 200-pixel hull sample bounds computation and may miss useful
candidates. Blur, noise, excitation and detector response are simplified.

Run from Python/ with lumic[fpbase] installed:
    python -m evaluations.evaluate_alexa_blind_spokes
Or reuse saved FPbase curves using --input-spectra PATH. Output defaults to
Python/evaluations/results/alexa_blind_spokes and can be set with --output-dir.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits
from lumic import essential_spectral_pixels, unique_profiles, normalize_components, mcr_als, positive_least_squares
from lumic.evaluation import evaluate_factors
from lumic.simulation import SpectralDetector
from ._execution import record_evaluation
from .evaluate_alexa_reference_refinement import (
    DYES, MAX_ITERATIONS, MIN_FIT_COUNTS, NOISE_SEED, TOL_PERCENT,
    fetch_spectra, sample_references, save_image_figures, simulate_spoke_image,
    summarize,
)

HULL_PIXELS = 200
FIT_PIXELS = 512
UNIQUE_PROFILES_F_PERCENT = 0.5
OUTPUT = Path(__file__).resolve().parent / "results" / "alexa_blind_spokes"


@record_evaluation("output_dir")
def main(output_dir=OUTPUT, input_spectra=None):
    output_dir = Path(output_dir)
    curves = fetch_spectra() if input_spectra is None else json.loads(Path(input_spectra).read_text())
    (output_dir / "fpbase_spectra.json").write_text(json.dumps(curves, indent=2) + "\n")
    detector = SpectralDetector.from_profile("980_32ch")
    exact, _, _ = sample_references(curves, detector)
    rng = np.random.default_rng(NOISE_SEED)
    truth, expected, observed = simulate_spoke_image(exact, rng)
    pixels = observed.reshape(-1, detector.n_channels)
    eligible = np.flatnonzero(pixels.sum(axis=1) >= MIN_FIT_COUNTS)
    if len(eligible) < len(DYES):
        raise ValueError("Not enough signal pixels for the requested components")
    hull_ids = rng.choice(eligible, min(HULL_PIXELS, len(eligible)), replace=False)
    # SVD uses NumPy's global RNG; restore it for callers after selection.
    state = np.random.get_state()
    np.random.seed(NOISE_SEED)
    try:
        with threadpool_limits(limits=1):
            candidates, hull_indices = essential_spectral_pixels(pixels[hull_ids], npc=len(DYES))
            starts, selected = unique_profiles(candidates.T, nr=len(DYES), f=UNIQUE_PROFILES_F_PERCENT)
    finally:
        np.random.set_state(state)
    starts = normalize_components(starts, do_norm="L1")
    selected_ids = hull_ids[hull_indices[np.asarray(selected, dtype=int)]]
    fit_ids = rng.choice(eligible, min(FIT_PIXELS, len(eligible)), replace=False)
    fit_ids = np.unique(np.concatenate((fit_ids, selected_ids)))
    with threadpool_limits(limits=1):
        initial_counts = positive_least_squares(pixels, starts, do_norm=False)
        _, refined, history, diagnostics = mcr_als(pixels[fit_ids], starts, nIter=MAX_ITERATIONS,
                                                    normL="L1", tol_percent=TOL_PERCENT,
                                                    return_diagnostics=True)
        final_counts = positive_least_squares(pixels, refined, do_norm=False)
    true_counts = truth.reshape(-1, len(DYES))
    results = {"initial": evaluate_factors(pixels, true_counts, exact, initial_counts, starts),
               "refined": evaluate_factors(pixels, true_counts, exact, final_counts, refined)}
    report = {"eligible_pixels": len(eligible), "hull_pixels": len(hull_ids),
              "hull_vertices": len(hull_indices), "fit_pixels": len(fit_ids),
              "selected_pixel_indices": selected_ids.tolist(),
              "iterations": diagnostics.iterations_completed, "best_iteration": diagnostics.best_iteration,
              "stop_reason": diagnostics.stop_reason,
              "results": {name: summarize(metrics) for name, metrics in results.items()}}
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    rows = []
    for i, name in enumerate(DYES):
        row = {"name": name, "spectrum_id": curves[i]["spectrum_id"]}
        for stage, metrics in results.items():
            row[f"{stage}_matched_index"] = int(metrics.component_order[i])
            row[f"{stage}_spectral_relative_l2"] = float(metrics.spectral_relative_l2_per_component[i])
            row[f"{stage}_abundance_relative_l2"] = float(metrics.abundance_relative_l2_per_component[i])
            row[f"{stage}_abundance_rmse"] = float(metrics.abundance_rmse_per_component[i])
        rows.append(row)
    with (output_dir / "components.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output_dir / "results.npz", observed=observed, expected=expected, truth=truth,
                        exact=exact, starts=starts, refined=refined, initial_counts=initial_counts,
                        refined_counts=final_counts, hull_indices=hull_ids, selected_indices=selected_ids,
                        fit_indices=fit_ids, channel_centers_nm=detector.channel_centers, history=history)
    fig = Figure(figsize=(14, 7), layout="constrained")
    for i, ax in enumerate(fig.subplots(2, 4).flat):
        ax.plot(detector.channel_centers, exact[i], label="True")
        ax.plot(detector.channel_centers, results["initial"].estimated_spectra[i], "--", label="Blind start (matched)")
        ax.plot(detector.channel_centers, results["refined"].estimated_spectra[i], label="ALS (matched)")
        ax.set(title=DYES[i], xlabel="Wavelength (nm)", ylabel="Fraction of signal")
        ax.legend(fontsize=7)
    fig.savefig(output_dir / "spectra.png", dpi=140)
    save_image_figures(output_dir, observed, truth, results,
                       columns=(("True", None), ("Blind start", "initial"),
                                ("Start error", "initial"), ("ALS refined", "refined"),
                                ("ALS error", "refined")))
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--input-spectra", type=Path)
    args = parser.parse_args()
    main(args.output_dir, args.input_spectra)
