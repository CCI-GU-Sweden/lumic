"""Compare exact, imperfect and ALS-refined references for eight Alexa dyes.

This simulation asks whether approximate known spectra help unmix an image,
when the references are close to, but not exactly, the spectra in the sample.
It is a complement to blind selection: this experiment supplies eight starting
spectra and does not use the convex hull to discover them.

We retrieve eight Alexa Fluor emission curves from FPbase and sample them with
Lumic's approximate 32-channel LSM 980 detector. Eight fluorescent spokes are
blurred by a Gaussian PSF and measured with Poisson noise. To make imperfect
references, we independently draw a wavelength shift uniformly from -10 to
+10 nm and a width multiplier uniformly from 0.9 to 1.1 for each dye. Each
curve is shifted and stretched around its own emission peak BEFORE sampling
on the detector. A fixed seed makes both the perturbations and noise repeatable.

We fit the same measured image in three ways: exact references (an ideal
control), imperfect references, and references refined by MCR-ALS starting
from the imperfect spectra. ALS fits a fixed sample of signal pixels, then its
refined spectra are used to fit the complete image. The exact-reference control
uses the spectra that generated the image. The true abundance maps enter only
after fitting, when computing recovery errors. Output includes per-dye spectral
and abundance errors, reconstruction errors, selected perturbations, spectra,
plots, an RGB preview of the measured image, abundance and signed-error maps,
the exact downloaded FPbase curves, and a run manifest.

This is one controlled, favorable simulation, not proof that ALS always
improves recovery or that eight dyes can be resolved in an experimental image.
A smaller reconstruction error alone does not prove that recovered spectra or
abundances are correct. The blur and noise are simplified, not a calibrated
model of a particular microscope. A dye's excitation and detector response are
not modeled; counts here represent ideal detected contributions.

Run from Python/ with the optional FPbase dependency installed::

    python -m evaluations.evaluate_alexa_reference_refinement

The first run requires internet access. To repeat using saved curves, pass
``--input-spectra PATH`` pointing to the generated ``fpbase_spectra.json``.
Use ``--output-dir PATH`` to select a results folder.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from lumic import SpectralImage, mcr_als, positive_least_squares
from lumic.evaluation import evaluate_factors
from lumic.simulation import GaussianPSF, Line, SamplingGrid, Scene2D, SpectralDetector, render_scene
from ._execution import record_evaluation

DYES = ("Alexa Fluor 405", "Alexa Fluor 488", "Alexa Fluor 514", "Alexa Fluor 532",
        "Alexa Fluor 546", "Alexa Fluor 568", "Alexa Fluor 594", "Alexa Fluor 647")
SPECTRUM_QUERY = "query GetSpectrum($id: Int!) { spectrum(id: $id) { id subtype data } }"
NOISE_SEED = 2026
PERTURBATION_SEED = 2027
FIT_SEED = 2028
MAX_SHIFT_NM = 10.0
MIN_WIDTH_FACTOR = 0.9
MAX_WIDTH_FACTOR = 1.1
BLUR_FWHM_UM = 0.30
PIXEL_SIZE_UM = 0.12
IMAGE_SHAPE = (64, 64)
SPOKE_LENGTH_UM = 3.2
SPOKE_WIDTH_UM = 0.30
SPOKE_COUNTS = 5000.0
MIN_FIT_COUNTS = 100.0
MAX_FIT_PIXELS = 512
MAX_ITERATIONS = 500
TOL_PERCENT = 0.1
OUTPUT = Path(__file__).resolve().parent / "results" / "alexa_reference_refinement"


def fetch_spectra():
    """Read dye emission curves and their IDs from FPbase."""
    try:
        import fpbase
    except ModuleNotFoundError as exc:
        raise ImportError("Install the optional FPbase dependency: pip install 'lumic[fpbase]'") from exc
    curves = []
    for name in DYES:
        fluor = fpbase.get_fluorophore(name)
        spectra = [s for s in fluor.default_state.spectra if s.subtype == "EM"]
        if len(spectra) != 1:
            raise ValueError(f"{name}: expected one emission spectrum, found {len(spectra)}")
        spectrum_id = int(spectra[0].id)
        response = fpbase.graphql_query(SPECTRUM_QUERY, variables={"id": spectrum_id})
        if response.get("errors"):
            raise ValueError(f"FPbase error for {name}: {response['errors']}")
        curves.append({"name": name, "spectrum_id": spectrum_id,
                       "data": response["data"]["spectrum"]["data"]})
    return curves


def sample_references(curves, detector):
    """Return normalized true and perturbed curves and the drawn changes."""
    if [curve["name"] for curve in curves] != list(DYES):
        raise ValueError("Input curves must contain the configured dyes in order")
    rng = np.random.default_rng(PERTURBATION_SEED)
    shifts = rng.uniform(-MAX_SHIFT_NM, MAX_SHIFT_NM, len(DYES))
    widths = rng.uniform(MIN_WIDTH_FACTOR, MAX_WIDTH_FACTOR, len(DYES))
    exact, imperfect, changes = [], [], []
    for curve, shift, width in zip(curves, shifts, widths):
        samples = np.asarray(curve["data"], dtype=float)
        if samples.ndim != 2 or samples.shape[1] != 2 or len(samples) < 2:
            raise ValueError(f"Invalid spectrum for {curve['name']}")
        wave, intensity = samples.T
        peak = wave[np.argmax(intensity)]
        shifted_wave = peak + shift + width * (wave - peak)
        exact.append(detector.sample(wave, intensity))
        imperfect.append(detector.sample(shifted_wave, intensity))
        changes.append({"name": curve["name"], "spectrum_id": curve["spectrum_id"],
                        "peak_nm": float(peak), "shift_nm": float(shift),
                        "width_factor": float(width)})
    exact, imperfect = np.asarray(exact), np.asarray(imperfect)
    if np.any(exact.sum(axis=1) <= 0) or np.any(imperfect.sum(axis=1) <= 0):
        raise ValueError("Every spectrum must have signal within the detector")
    return exact / exact.sum(axis=1, keepdims=True), imperfect / imperfect.sum(axis=1, keepdims=True), changes


def make_scene():
    """Create one equally bright radial spoke per dye."""
    center = (IMAGE_SHAPE[1] * PIXEL_SIZE_UM / 2, IMAGE_SHAPE[0] * PIXEL_SIZE_UM / 2)
    lines = []
    for index, name in enumerate(DYES):
        angle = 2 * np.pi * index / len(DYES)
        endpoint = (center[0] + SPOKE_LENGTH_UM * np.cos(angle),
                    center[1] + SPOKE_LENGTH_UM * np.sin(angle))
        lines.append(Line(center, endpoint, SPOKE_WIDTH_UM, {name: SPOKE_COUNTS}))
    return Scene2D(DYES, tuple(lines))


def simulate_spoke_image(exact_spectra, noise_rng):
    """Return blurred abundance truth, expected counts, and noisy counts."""
    grid = SamplingGrid(IMAGE_SHAPE, pixel_size_um=PIXEL_SIZE_UM)
    psf = GaussianPSF({name: BLUR_FWHM_UM for name in DYES})
    truth = render_scene(make_scene(), grid, psf, oversample=3).blurred_counts
    expected = truth @ exact_spectra
    observed = noise_rng.poisson(expected).astype(float)
    return truth, expected, observed


def summarize(metrics):
    return {"spectral_relative_l2_global": float(metrics.spectral_relative_l2_global),
            "abundance_relative_l2_global": float(metrics.abundance_relative_l2_global),
            "abundance_rmse_global": float(metrics.abundance_rmse_global),
            "reconstruction_relative_l2": float(metrics.reconstruction_relative_l2)}


def save_image_figures(output_dir, observed, truth, results, columns=None):
    """Show the measured image and matched abundance maps against truth."""
    rgb = SpectralImage(data=observed, axes="YXC").to_rgb().data
    fig = Figure(figsize=(10, 4.5), layout="constrained")
    rgb_ax, signal_ax = fig.subplots(1, 2)
    rgb_ax.imshow(rgb)
    rgb_ax.set_title("Measured image: channel-order RGB preview")
    rgb_ax.axis("off")
    signal = signal_ax.imshow(observed.sum(axis=-1), cmap="magma")
    signal_ax.set_title("Measured total signal (counts)")
    signal_ax.axis("off")
    fig.colorbar(signal, ax=signal_ax, label="Counts per pixel")
    fig.suptitle("Eight simulated spokes after blur and Poisson noise")
    fig.savefig(output_dir / "measured_image.png", dpi=150)

    # Matching and scaling use the same truth audit as the numerical metrics.
    estimates = {stage: result.estimated_abundances.reshape(truth.shape)
                 for stage, result in results.items()}
    if columns is None:
        columns = (("True", None), ("Exact", "exact"), ("Exact error", "exact"),
                   ("Imperfect", "imperfect"), ("Imperfect error", "imperfect"),
                   ("ALS refined", "refined"), ("ALS error", "refined"))
    fig = Figure(figsize=(2.8 * len(columns), 18), layout="constrained")
    axes = fig.subplots(len(DYES), len(columns), squeeze=False)
    for i, name in enumerate(DYES):
        true_map = truth[..., i]
        abundance_max = max(float(true_map.max()),
                            *(float(value[..., i].max()) for value in estimates.values()), 1e-12)
        error_max = max(*(float(np.abs(value[..., i] - true_map).max())
                          for value in estimates.values()), 1e-12)
        for j, (label, stage) in enumerate(columns):
            ax = axes[i, j]
            if stage is None:
                data, cmap, low, high = true_map, "viridis", 0, abundance_max
            elif "error" in label.lower():
                data, cmap, low, high = estimates[stage][..., i] - true_map, "RdBu_r", -error_max, error_max
            else:
                data, cmap, low, high = estimates[stage][..., i], "viridis", 0, abundance_max
            image = ax.imshow(data, cmap=cmap, vmin=low, vmax=high)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(label)
            if j == 0:
                ax.set_ylabel(name.replace("Alexa Fluor ", "AF "), fontsize=14, fontweight="bold")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Abundance maps and signed errors (estimated − true), in counts per pixel\n"
                 "Per dye, abundance panels share a scale and error panels share a symmetric scale")
    fig.savefig(output_dir / "abundance_maps_and_errors.png", dpi=140)


@record_evaluation("output_dir")
def main(output_dir=OUTPUT, input_spectra=None):
    output_dir = Path(output_dir)
    curves = fetch_spectra() if input_spectra is None else json.loads(Path(input_spectra).read_text())
    (output_dir / "fpbase_spectra.json").write_text(json.dumps(curves, indent=2) + "\n")
    detector = SpectralDetector.from_profile("980_32ch")
    exact, imperfect, changes = sample_references(curves, detector)
    truth, expected, observed = simulate_spoke_image(exact, np.random.default_rng(NOISE_SEED))
    pixels = observed.reshape(-1, detector.n_channels)
    eligible = np.flatnonzero(pixels.sum(axis=1) >= MIN_FIT_COUNTS)
    if not len(eligible):
        raise ValueError("No pixels meet the fitting threshold")
    fit_ids = np.random.default_rng(FIT_SEED).choice(eligible, min(MAX_FIT_PIXELS, len(eligible)), replace=False)
    with threadpool_limits(limits=1):
        exact_counts = positive_least_squares(pixels, exact, do_norm=False)
        initial_counts = positive_least_squares(pixels, imperfect, do_norm=False)
        _, refined, history, diagnostics = mcr_als(pixels[fit_ids], imperfect, nIter=MAX_ITERATIONS,
                                                    normL="L1", tol_percent=TOL_PERCENT,
                                                    return_diagnostics=True)
        refined_counts = positive_least_squares(pixels, refined, do_norm=False)
    true_counts = truth.reshape(-1, len(DYES))
    results = {"exact": evaluate_factors(pixels, true_counts, exact, exact_counts, exact),
               "imperfect": evaluate_factors(pixels, true_counts, exact, initial_counts, imperfect),
               "refined": evaluate_factors(pixels, true_counts, exact, refined_counts, refined)}
    report = {"changes": changes, "eligible_pixels": len(eligible), "fit_pixels": len(fit_ids),
              "iterations": diagnostics.iterations_completed, "best_iteration": diagnostics.best_iteration,
              "stop_reason": diagnostics.stop_reason, "results": {name: summarize(value) for name, value in results.items()}}
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    rows = []
    for index, change in enumerate(changes):
        row = dict(change)
        for stage, metrics in results.items():
            row[f"{stage}_matched_index"] = int(metrics.component_order[index])
            row[f"{stage}_spectral_relative_l2"] = float(metrics.spectral_relative_l2_per_component[index])
            row[f"{stage}_abundance_relative_l2"] = float(metrics.abundance_relative_l2_per_component[index])
            row[f"{stage}_abundance_rmse"] = float(metrics.abundance_rmse_per_component[index])
        rows.append(row)
    with (output_dir / "components.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output_dir / "results.npz", observed=observed, expected=expected, truth=truth,
                        exact=exact, imperfect=imperfect, refined=refined, fit_indices=fit_ids,
                        exact_counts=exact_counts, imperfect_counts=initial_counts, refined_counts=refined_counts,
                        channel_centers_nm=detector.channel_centers, history=history)
    fig = Figure(figsize=(14, 7), layout="constrained")
    for index, ax in enumerate(fig.subplots(2, 4).flat):
        ax.plot(detector.channel_centers, exact[index], label="True")
        ax.plot(detector.channel_centers, imperfect[index], "--", label="Starting reference")
        ax.plot(detector.channel_centers, results["refined"].estimated_spectra[index], label="ALS matched")
        ax.set(title=DYES[index], xlabel="Wavelength (nm)", ylabel="Fraction of signal")
        ax.legend(fontsize=7)
    fig.savefig(output_dir / "spectra.png", dpi=140)
    save_image_figures(output_dir, observed, truth, results)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--input-spectra", type=Path)
    args = parser.parse_args()
    main(args.output_dir, args.input_spectra)
