"""
simulator.py
============
The physics engine of the project.

It builds an eclipsing binary star system from physical inputs (masses, orbit
size, eccentricity, tilt, star sizes, temperatures) and produces the light
curve a telescope would record.

Steps inside the simulator
--------------------------
1. Newton / Kepler's 3rd law   -> orbital period from the masses and orbit size
2. Kepler's equation           -> where the stars are at any moment
3. Sky projection              -> what Earth sees (tilt / inclination matters here)
4. Circle overlap              -> how much of the far star is hidden
5. Brightness                  -> total light = light of star 1 + light of star 2 - hidden light
6. Noise                       -> real telescopes are never perfect

Simplifications (say these out loud in the presentation, it makes you look careful):
  * stars are uniform bright discs (no limb darkening)
  * only two bodies, no tidal distortion, no reflection effect
  * brightness comes from the Stefan-Boltzmann law, flux ~ R^2 * T^4
"""

from dataclasses import dataclass, asdict
import numpy as np

# Handy constants
RSUN_PER_AU = 215.032      # 1 AU expressed in solar radii
DAYS_PER_YEAR = 365.25


# ---------------------------------------------------------------------------
# 1. The system definition
# ---------------------------------------------------------------------------
@dataclass
class BinarySystem:
    """All the numbers that describe one eclipsing binary."""
    m1: float = 1.2        # mass of star 1 (solar masses)
    m2: float = 0.8        # mass of star 2 (solar masses)
    a_rsun: float = 12.0   # size of the orbit, semi-major axis (solar radii)
    ecc: float = 0.1       # eccentricity (0 = circle, close to 1 = very stretched)
    omega_deg: float = 60.0  # argument of periastron (rotates the orbit's long axis)
    incl_deg: float = 88.0   # tilt: 90 = edge-on (eclipses), 0 = face-on (no eclipses)
    r1_rsun: float = 1.4   # radius of star 1 (solar radii)
    r2_rsun: float = 0.9   # radius of star 2 (solar radii)
    t1_k: float = 6200.0   # surface temperature of star 1 (kelvin)
    t2_k: float = 4800.0   # surface temperature of star 2 (kelvin)

    def as_dict(self):
        return asdict(self)

    # ---- derived quantities -------------------------------------------------
    @property
    def period_days(self):
        """Kepler's third law: P^2 = a^3 / (M1 + M2), with a in AU and P in years."""
        a_au = self.a_rsun / RSUN_PER_AU
        p_years = np.sqrt(a_au ** 3 / (self.m1 + self.m2))
        return float(p_years * DAYS_PER_YEAR)

    @property
    def r1_frac(self):
        """Radius of star 1 as a fraction of the orbit size."""
        return self.r1_rsun / self.a_rsun

    @property
    def r2_frac(self):
        return self.r2_rsun / self.a_rsun

    @property
    def surface_brightness_ratio(self):
        """Light per unit area of star 2 compared to star 1 (Stefan-Boltzmann: T^4)."""
        return (self.t2_k / self.t1_k) ** 4


# ---------------------------------------------------------------------------
# 2. Kepler's equation
# ---------------------------------------------------------------------------
def solve_kepler(mean_anomaly, ecc, iterations=30):
    """
    Solve  E - e*sin(E) = M  for the eccentric anomaly E using Newton's method.
    Works on whole numpy arrays at once.
    """
    M = np.asarray(mean_anomaly, dtype=float)
    E = M + ecc * np.sin(M)                      # good starting guess
    for _ in range(iterations):
        E = E - (E - ecc * np.sin(E) - M) / (1.0 - ecc * np.cos(E))
    return E


def true_anomaly_from_E(E, ecc):
    """Convert eccentric anomaly E to true anomaly (the real angle on the orbit)."""
    return 2.0 * np.arctan2(np.sqrt(1 + ecc) * np.sin(E / 2),
                            np.sqrt(1 - ecc) * np.cos(E / 2))


def mean_anomaly_at_primary_eclipse(ecc, omega):
    """
    Mean anomaly at the moment star 2 passes exactly in front of star 1.
    That happens when (true anomaly + omega) = 90 degrees.
    We call this moment orbital phase 0.
    """
    nu = np.pi / 2 - omega
    E = 2.0 * np.arctan2(np.sqrt(1 - ecc) * np.sin(nu / 2),
                         np.sqrt(1 + ecc) * np.cos(nu / 2))
    return E - ecc * np.sin(E)


# ---------------------------------------------------------------------------
# 3. Positions of the two stars as seen from Earth
# ---------------------------------------------------------------------------
def orbit_state(system, phase):
    """
    For each orbital phase (0 to 1, phase 0 = star 1 eclipsed) return:
        x, y  : sky position of star 2 relative to star 1, in units of the orbit size a
        z     : depth. z > 0 means star 2 is closer to Earth than star 1
        sep   : apparent (projected) distance between the two star centres
    """
    phase = np.asarray(phase, dtype=float)
    omega = np.radians(system.omega_deg)
    incl = np.radians(system.incl_deg)
    e = system.ecc

    M = 2 * np.pi * phase + mean_anomaly_at_primary_eclipse(e, omega)
    E = solve_kepler(M, e)
    nu = true_anomaly_from_E(E, e)
    r = 1.0 - e * np.cos(E)               # distance between stars, in units of a

    theta = nu + omega
    x = r * np.cos(theta)
    y = r * np.sin(theta) * np.cos(incl)
    z = r * np.sin(theta) * np.sin(incl)
    sep = np.hypot(x, y)
    return x, y, z, sep


def star_positions(system, phase):
    """
    Positions of each star around the centre of mass (for drawing the sky view).
    The heavier star moves less.
    """
    x, y, z, _ = orbit_state(system, phase)
    total = system.m1 + system.m2
    f1 = -system.m2 / total      # star 1 sits on the opposite side of the centre of mass
    f2 = system.m1 / total
    return (f1 * x, f1 * y, f1 * z), (f2 * x, f2 * y, f2 * z)


# ---------------------------------------------------------------------------
# 4. Eclipse geometry: how much of one disc is covered by the other
# ---------------------------------------------------------------------------
def overlap_area(d, r_a, r_b):
    """
    Area where two circles overlap.
      d    : distance between the centres (numpy array)
      r_a, r_b : radii (numbers)
    Three cases: no overlap, one circle fully inside the other, partial overlap.
    """
    d = np.asarray(d, dtype=float)
    area = np.zeros_like(d)

    small, big = min(r_a, r_b), max(r_a, r_b)

    # Case 1: small circle completely inside the big one (total / annular eclipse)
    inside = d <= (big - small)
    area[inside] = np.pi * small ** 2

    # Case 2: partial overlap (the lens-shaped formula)
    partial = (d > (big - small)) & (d < (r_a + r_b))
    dd = d[partial]
    cos_a = np.clip((dd ** 2 + r_a ** 2 - r_b ** 2) / (2 * dd * r_a), -1, 1)
    cos_b = np.clip((dd ** 2 + r_b ** 2 - r_a ** 2) / (2 * dd * r_b), -1, 1)
    alpha = np.arccos(cos_a)
    beta = np.arccos(cos_b)
    tri = 0.5 * np.sqrt(np.clip((-dd + r_a + r_b) * (dd + r_a - r_b) *
                                (dd - r_a + r_b) * (dd + r_a + r_b), 0, None))
    area[partial] = r_a ** 2 * alpha + r_b ** 2 * beta - tri

    # Case 3: no overlap -> area stays 0
    return area


# ---------------------------------------------------------------------------
# 5. The light curve
# ---------------------------------------------------------------------------
def light_curve_from_phase(system, phase):
    """
    Relative brightness (1.0 = no eclipse) at the given orbital phases.
    """
    x, y, z, sep = orbit_state(system, phase)
    r1, r2 = system.r1_frac, system.r2_frac
    s1, s2 = 1.0, system.surface_brightness_ratio     # surface brightness of each star

    flux1 = s1 * np.pi * r1 ** 2       # total light of star 1
    flux2 = s2 * np.pi * r2 ** 2       # total light of star 2
    total = flux1 + flux2

    hidden_area = overlap_area(sep, r1, r2)

    # z > 0 : star 2 is in front, so star 1 is the one being hidden
    star2_in_front = z > 0
    lost = np.where(star2_in_front, s1 * hidden_area, s2 * hidden_area)

    return (total - lost) / total


def light_curve_in_time(system, times_days, t0_days=0.0):
    """
    Light curve at real observation times (days).
    t0_days is the time of the first primary eclipse (so we can shift the pattern).
    """
    period = system.period_days
    phase = ((np.asarray(times_days) - t0_days) / period) % 1.0
    return light_curve_from_phase(system, phase)


def eclipse_depths(system, n=4000):
    """
    Depth of the two eclipses measured from a very fine, noise-free curve.
    Returns (primary_depth, secondary_depth, is_eclipsing).
    Primary = star 1 hidden (phase 0).  Secondary = star 2 hidden (roughly phase 0.5).
    """
    phase = np.linspace(0, 1, n, endpoint=False)
    flux = light_curve_from_phase(system, phase)
    _, _, z, _ = orbit_state(system, phase)
    prim = 1.0 - flux[z > 0].min() if np.any(z > 0) else 0.0
    sec = 1.0 - flux[z <= 0].min() if np.any(z <= 0) else 0.0
    return float(prim), float(sec), bool(max(prim, sec) > 1e-4)


# ---------------------------------------------------------------------------
# 6. Observing: cadence, noise, gaps
# ---------------------------------------------------------------------------
def observe(system, duration_days=30.0, cadence_min=30.0, noise_sigma=0.005,
            t0_days=0.0, gap_fraction=0.0, rng=None):
    """
    Pretend to be a telescope: record brightness every `cadence_min` minutes for
    `duration_days`, add random noise, and optionally drop some points (bad weather).

    noise_sigma : typical error as a fraction of brightness (0.005 = 0.5 %)
    Returns (times, flux).
    """
    rng = np.random.default_rng() if rng is None else rng
    times = np.arange(0.0, duration_days, cadence_min / (24 * 60))
    clean = light_curve_in_time(system, times, t0_days)
    noisy = clean + rng.normal(0.0, noise_sigma, size=times.size)

    if gap_fraction > 0:
        keep = rng.random(times.size) > gap_fraction
        return times[keep], noisy[keep]
    return times, noisy




def random_system(rng):
    """
    Draw a random but realistic binary. Used by the dataset generator.
    Period ends up between roughly 0.6 and 12 days.
    """
    m1 = rng.uniform(0.8, 2.0)
    m2 = m1 * rng.uniform(0.4, 1.0)
    r1 = rng.uniform(0.8, 2.2)
    r2 = r1 * rng.uniform(0.4, 1.0)
    t1 = rng.uniform(5000, 9000)
    t2 = t1 * rng.uniform(0.55, 1.0)

    a = rng.uniform(5.0, 22.0)
    # make sure the stars do not touch each other
    a = max(a, (r1 + r2) * 1.8)

    ecc = rng.choice([0.0, rng.uniform(0.0, 0.4)], p=[0.35, 0.65])
    omega = rng.uniform(0, 360)
    incl = rng.uniform(70, 90)          # most random tilts still look flat, some eclipse
    return BinarySystem(m1=m1, m2=m2, a_rsun=a, ecc=ecc, omega_deg=omega,
                        incl_deg=incl, r1_rsun=r1, r2_rsun=r2, t1_k=t1, t2_k=t2)
