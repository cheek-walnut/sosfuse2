#!/usr/bin/env python3
"""Draw Figure 1 of docs/VALIDATION.md from backward_mc_spectra.csv, mystic_compare.csv,
mystic_compare_102.csv and mystic_compare_105.csv next to this file.

    uv run --no-project --with matplotlib --with numpy python docs/validation/plot_validation.py

Panel (a) shows absolute radiance spectra at six solar zenith angles. Panels (b)–(g) show the
percentage differences of backward MC and MYSTIC from the engine, with ±1 standard error.
MYSTIC covers the first five angles. The output is mystic_vs_engine.png.
"""
import csv
from pathlib import Path

import figure_style as style
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE / "mystic_vs_engine.png"
MYSTIC_FILES = {
    "mystic_compare.csv": (93, 96, 99),
    "mystic_compare_102.csv": (102,),
    "mystic_compare_105.csv": (105,),
}
SZA_STYLE = {
    93: (style.BLUE, "o"), 96: (style.VERMILLION, "s"), 99: (style.GREEN, "^"),
    102: (style.PURPLE, "D"), 105: (style.ORANGE, "v"), 108: (style.SKY, "P"),
}
RESIDUAL_LIMITS = {93: (-0.7, 0.7), 96: (-2.6, 2.6), 99: (-3, 3),
                   102: (-7, 7), 105: (-10, 10), 108: (-3, 3)}


def read_spectra(path, angles):
    """Index the spectra of the 20.25° / 0.5° pixel by angle and wavelength."""
    rows = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(line for line in f if line.strip() and not line.startswith("#")):
            key = float(row["sza_deg"]), float(row["wavelength_nm"])
            assert (float(row["view_elevation_deg"]), float(row["relative_azimuth_deg"])) == (20.25, 0.5), (path, key)
            assert key not in rows, (path, "duplicate wavelength at SZA", key)
            rows[key] = {k: float(v) for k, v in row.items()}
    wavelengths = {wl for _, wl in rows}
    assert len(wavelengths) == 30, (path, "expected 30 wavelengths", len(wavelengths))
    assert rows.keys() == {(sza, wl) for sza in angles for wl in wavelengths}, (path, "incomplete spectral grid")
    return rows


def residuals(ax, wl, intensity, se, engine, marker, colour, *, filled):
    ax.errorbar(wl, 100 * (intensity / engine - 1), yerr=100 * se / engine,
                linestyle="none", marker=marker, ms=2.7 if filled else 3.7,
                color=colour, mfc=colour if filled else "white", mew=0.6,
                elinewidth=0.65, capsize=0)


def main():
    mc = read_spectra(HERE / "backward_mc_spectra.csv", SZA_STYLE)
    mystic = {}
    for filename, angles in MYSTIC_FILES.items():
        mystic.update(read_spectra(HERE / filename, angles))
    assert mystic.keys() == {key for key in mc if key[0] != 108}, "unmatched MYSTIC wavelengths"
    for key, row in mystic.items():
        assert np.isclose(row["engine_I"], mc[key]["engine_I"], rtol=1e-6, atol=0), ("engine_I mismatch", key)

    style.apply()
    fig = plt.figure(figsize=(style.TWO_COL, 6.75))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.55, 1, 1], left=0.105, right=0.985,
                          bottom=0.075, top=0.935, hspace=0.54, wspace=0.29)
    top = fig.add_subplot(gs[0, :])
    style.panel_label(top, "a", x=-0.09)
    handles = [Line2D([], [], color=style.INK, label="engine"),
               Line2D([], [], ls="none", marker="o", ms=3, color=style.INK, label="backward MC"),
               Line2D([], [], ls="none", marker="o", ms=4.5, mfc="none", color=style.INK, label="MYSTIC")]
    top.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.015), ncol=3)
    top.set_title("Absolute radiance", loc="left", color=style.INK)
    top.set_yscale("log")
    top.set_ylabel(r"$L/E_0$ (sr$^{-1}$)")
    top.set_xlabel("wavelength (nm)")
    top.set_xlim(355, 855)

    for n, (sza, (colour, marker)) in enumerate(SZA_STYLE.items()):
        keys = sorted(key for key in mc if key[0] == sza)
        wl = np.array([key[1] for key in keys])
        engine = np.array([mc[key]["engine_I"] for key in keys])
        intensity = np.array([mc[key]["mc_I"] for key in keys])
        se = np.array([mc[key]["mc_I_se"] for key in keys])
        top.plot(wl, engine, color=colour)
        top.plot(wl, intensity, ls="none", marker=marker, ms=2.6, mew=0, color=colour)
        top.annotate(f"{sza}°", (wl[-1], engine[-1]), xytext=(4, 0), textcoords="offset points",
                     va="center", color=style.INK, fontsize=7)

        ax = fig.add_subplot(gs[1 + n // 3, n % 3])
        ax.axhline(0, color=style.INK, lw=0.6)
        if sza != 108:
            mystic_i = np.array([mystic[key]["mystic_I"] for key in keys])
            mystic_se = np.array([mystic[key]["mystic_I_se"] for key in keys])
            top.plot(wl, mystic_i, ls="none", marker=marker, ms=4.8, mfc="none", mec=colour, mew=0.65)
            residuals(ax, wl, mystic_i, mystic_se, engine, marker, style.MUTED, filled=False)
        residuals(ax, wl, intensity, se, engine, marker, colour, filled=True)
        ax.set_ylim(*RESIDUAL_LIMITS[sza])
        ax.set_xlim(350, 840)
        ax.set_xticks([400, 500, 600, 700, 800])
        style.panel_label(ax, "bcdefg"[n], x=0)
        ax.set_title(f"SZA {sza}°", x=0.17, loc="left")
        if n % 3 == 0:
            ax.set_ylabel("reference / engine − 1 (%)")
        if n >= 3:
            ax.set_xlabel("wavelength (nm)")
    fig.text(0.985, 0.585, "Error bars show ±1 SE", ha="right", va="bottom", fontsize=7, color=style.MUTED)
    fig.savefig(OUT, dpi=300, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
