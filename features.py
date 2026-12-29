"""
features.py
===========
Turns a raw, noisy light curve into a handful of numbers (features) that a
machine learning model can use.

The main steps:
  1. Estimate the period (Phase Dispersion Minimisation, explained below)
  2. Fold the light curve on that period and average it into bins
  3. Measure the eclipses from the folded curve (depth, width, position)

Phase Dispersion Minimisation (PDM), in plain words
---------------------------------------------------
Guess a period, then "fold" the data: stack every cycle on top of the previous
one. If the guess is right, all the dips line up and the stacked points form a
clean curve (low scatter). If the guess is wrong, the dips smear everywhere
(high scatter). We try thousands of guesses and keep the one with the least
scatter.
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Period search
# ---------------------------------------------------------------------------
def _theta_for_periods(times, flux, periods, n_bins):
    """
    PDM statistic for many trial periods at once.
    theta close to 0  -> data folds into a clean curve (good period)
    theta close to 1  -> data is just scatter (bad period)
    """
    n = times.size
    phase = (times[None, :] / periods[:, None]) % 1.0
    bins = np.minimum((phase * n_bins).astype(np.int64), n_bins - 1)
    offsets = (np.arange(periods.size)[:, None] * n_bins)
    flat = (bins + offsets).ravel()
    flux_rep = np.broadcast_to(flux, (periods.size, n)).ravel()

    size = periods.size * n_bins
    count = np.bincount(flat, minlength=size).astype(float)
    sums = np.bincount(flat, weights=flux_rep, minlength=size)
    sq = np.bincount(flat, weights=flux_rep ** 2, minlength=size)

    count = count.reshape(periods.size, n_bins)
    sums = sums.reshape(periods.size, n_bins)
    sq = sq.reshape(periods.size, n_bins)

    with np.errstate(divide="ignore", invalid="ignore"):
        within = sq.sum(axis=1) - np.nansum(np.where(count > 0, sums ** 2 / count, 0.0), axis=1)
    total = np.sum((flux - flux.mean()) ** 2)
    return within / total


def _local_minima(theta, how_many):
    """Indices of the lowest local minima of the theta curve."""
    inner = np.arange(1, theta.size - 1)
    is_min = (theta[inner] <= theta[inner - 1]) & (theta[inner] <= theta[inner + 1])
    idx = inner[is_min]
    return idx[np.argsort(theta[idx])][:how_many]


def estimate_period(times, flux, p_min=0.4, p_max=15.0):
    """
    Search for the period. Returns (period, theta).

    1. Coarse search over thousands of trial periods.
    2. Keep the best few candidates (plus half and double of the best one).
    3. Re-check every candidate with a fine search and finer bins.
    4. Pick the winner. If two candidates are almost tied we take the shorter
       period, because folding at 2P always works about as well as P.
    """
    duration = times[-1] - times[0] + 1e-9
    flux = flux - flux.mean()

    # 1. coarse grid, evenly spaced in frequency
    n_bins = 25
    df = 0.3 / (n_bins * duration)
    freqs = np.arange(1.0 / p_max, 1.0 / p_min, df)
    periods = 1.0 / freqs
    step = 2 if times.size > 1000 else 1          # use every 2nd point for speed here
    theta = _theta_for_periods(times[::step], flux[::step], periods, n_bins)

    # 2. candidates
    cand = list(periods[_local_minima(theta, 6)])
    best_coarse = periods[int(np.nanargmin(theta))]
    for extra in (best_coarse / 2, best_coarse * 2):
        if p_min <= extra <= p_max:
            cand.append(extra)

    # 3. fine search around each candidate
    results = []
    for p0 in cand:
        fine = np.linspace(p0 * 0.985, p0 * 1.015, 120)
        theta_f = _theta_for_periods(times, flux, fine, 60)
        k = int(np.nanargmin(theta_f))
        results.append((float(fine[k]), float(theta_f[k])))

    # 4. winner: shortest period whose theta is within 10 % of the best theta
    best_theta = min(r[1] for r in results)
    ok = [r for r in results if r[1] <= best_theta * 1.10 + 1e-4]
    return min(ok, key=lambda r: r[0])


# ---------------------------------------------------------------------------
# 2. Folded curve and eclipse measurements
# ---------------------------------------------------------------------------
def fold_and_bin(times, flux, period, n_bins=100):
    """Average the data into n_bins phase bins. Returns (bin_centres, mean_flux)."""
    phase = (times / period) % 1.0
    idx = np.minimum((phase * n_bins).astype(int), n_bins - 1)
    sums = np.bincount(idx, weights=flux, minlength=n_bins)
    cnt = np.bincount(idx, minlength=n_bins)
    mean = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)
    # fill any empty bin with its neighbours
    bad = np.isnan(mean)
    if bad.any():
        good_idx = np.where(~bad)[0]
        mean[bad] = np.interp(np.where(bad)[0], good_idx, mean[good_idx], period=n_bins)
    centres = (np.arange(n_bins) + 0.5) / n_bins
    return centres, mean


def measure_eclipses(centres, folded, noise):
    """
    Find the deepest dip (primary) and the second deepest dip away from it
    (secondary), then measure depth, width and where the secondary sits.
    """
    n = folded.size
    baseline = np.median(folded)                       # out of eclipse level
    # smooth lightly so one noisy bin does not pretend to be an eclipse
    kernel = np.ones(3) / 3
    smooth = np.convolve(np.r_[folded[-1], folded, folded[0]], kernel, mode="valid")

    i1 = int(np.argmin(smooth))
    depth1 = baseline - smooth[i1]

    # mask out the region around the primary, then look for the secondary
    dist = np.abs(((np.arange(n) - i1) + n / 2) % n - n / 2)
    mask = dist > max(3, int(0.06 * n))
    i2 = int(np.arange(n)[mask][np.argmin(smooth[mask])])
    depth2 = baseline - smooth[i2]

    def width_at(i, depth):
        """Fraction of the cycle spent below half the dip depth."""
        if depth <= 3 * noise / np.sqrt(max(n / 25, 1)):
            return 0.0
        half = baseline - depth / 2
        count = 0
        for step in (1, -1):
            j = i
            while smooth[j % n] < half and count < n:
                count += 1
                j += step
        return count / n

    w1 = width_at(i1, depth1)
    w2 = width_at(i2, depth2)

    # flat-bottomed dips (total eclipse) have a long floor: compare the bottom
    # to the dip depth over a few neighbouring bins
    neigh = smooth[[(i1 + k) % n for k in (-2, -1, 0, 1, 2)]]
    flat = 1.0 - (neigh.max() - neigh.min()) / max(depth1, 1e-6)
    flat = float(np.clip(flat, 0, 1))

    sec_phase = ((centres[i2] - centres[i1]) % 1.0)
    return depth1, depth2, sec_phase, w1, w2, flat


# ---------------------------------------------------------------------------
# 3. Everything together
# ---------------------------------------------------------------------------
def extract_features(times, flux):
    """Return a dict with the same names as FEATURE_COLUMNS in database.py."""
    flux = np.asarray(flux, dtype=float)
    flux = flux / np.median(flux)

    period, theta = estimate_period(times, flux)
    centres, folded = fold_and_bin(times, flux, period, n_bins=100)

    # noise estimate: scatter of the points around the folded curve
    idx = np.minimum(((times / period) % 1.0 * 100).astype(int), 99)
    resid = flux - folded[idx]
    noise = 1.4826 * np.median(np.abs(resid - np.median(resid)))

    d1, d2, sphase, w1, w2, flat = measure_eclipses(centres, folded, noise)

    return {
        "period": period, "depth1": float(d1), "depth2": float(d2),
        "second_dip_phase": float(sphase), "width1": float(w1), "width2": float(w2),
        "flatness": flat, "noise": float(noise),
        # textbook physics guess: depth ratio = (T_cool / T_hot)^4
        "physics_temp_ratio": float(np.clip(d2 / max(d1, 1e-6), 0, 1) ** 0.25),
    }
