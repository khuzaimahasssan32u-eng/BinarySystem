"""Live demo.  Run train.py once, then:  python app.py"""
import os
import pickle
import queue
import threading
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.widgets import Slider, Button
from simulator import BinarySystem, star_positions, observe, eclipse_depths
from features import extract_features, fold_and_bin
from train import TARGETS, true_values

SLIDERS = [("t1_k", "Temp star 1 (K)", 5000, 9000, 6500), ("t2_k", "Temp star 2 (K)", 3000, 9000, 5000),
           ("r1_rsun", "Radius star 1", 0.8, 2.2, 1.5), ("r2_rsun", "Radius star 2", 0.4, 2.2, 1.0),
           ("m1", "Mass star 1", 0.8, 2.0, 1.3), ("m2", "Mass star 2", 0.4, 2.0, 0.9),
           ("a_rsun", "Orbit size", 8, 22, 12), ("ecc", "Eccentricity", 0, 0.4, 0.05),
           ("incl_deg", "Tilt (deg)", 75, 90, 87), ("omega_deg", "Orbit rotation", 0, 360, 60),
           ("noise", "Noise (%)", 0.05, 2, 0.3), ("days", "Days observed", 5, 45, 20)]

def range_problem(s):
    """The AI is only reliable on systems like its training data. Returns why not, or None."""
    if s.t2_k > s.t1_k or s.t2_k < 0.55 * s.t1_k:
        return "Temp star 2 must be between\n55% and 100% of star 1."
    if s.r2_rsun > s.r1_rsun or s.r2_rsun < 0.4 * s.r1_rsun:
        return "Radius star 2 must be between\n40% and 100% of star 1."
    if s.m2 > s.m1 or s.m2 < 0.4 * s.m1:
        return "Mass star 2 must be between\n40% and 100% of star 1."
    if s.a_rsun < 1.8 * (s.r1_rsun + s.r2_rsun):
        return "Stars are too close.\nMake the orbit bigger."
    return None

def analyse(models, system, noise, days, rng):
    """What the telescope + AI can work out. Uses ONLY the noisy readings."""
    t, f = observe(system, days, 30, noise, rng=rng)
    feats = extract_features(t, f)
    X = pd.DataFrame([{**feats, "days": days}])
    out = {}
    for key, (est, err, floor, scale) in models.items():
        out[key] = (est.predict(X)[0], scale * max(err.predict(X)[0], floor))
    visible = feats["depth1"] > max(0.01, 2 * noise)
    return t, f, feats, out, visible

class App:
    def __init__(self):
        if not os.path.exists("model.pkl"):
            raise SystemExit("No trained model found. Run this first:  python train.py")
        with open("model.pkl", "rb") as fh:
            self.models = pickle.load(fh)
        self.rng = np.random.default_rng()
        self.sweep_queue = queue.Queue()
        self.sweep_running = False
        self.sweep_gen = 0
        self.fig = plt.figure(figsize=(13, 8.5))
        self.sky = self.fig.add_axes([0.04, 0.70, 0.55, 0.26])
        self.phot = self.fig.add_axes([0.06, 0.40, 0.25, 0.23])
        self.fold = self.fig.add_axes([0.36, 0.40, 0.24, 0.23])
        side = self.fig.add_axes([0.63, 0.40, 0.35, 0.56]); side.axis("off")
        self.text = side.text(0, 1, "", va="top", family="monospace", fontsize=10)
        self.sliders = {}
        for i, (name, label, lo, hi, val) in enumerate(SLIDERS):
            col, row = divmod(i, 6)
            ax = self.fig.add_axes([0.14 + 0.45 * col, 0.30 - 0.038 * row, 0.25, 0.022])
            self.sliders[name] = Slider(ax, label, lo, hi, valinit=val)
            self.sliders[name].on_changed(self.changed)
        self.buttons = []
        for x, label, action in [(0.14, "Run Test", self.run), (0.34, "Reveal truth", self.reveal),
                                 (0.54, "How long to observe?", self.how_long)]:
            b = Button(self.fig.add_axes([x, 0.03, 0.17, 0.05]), label)
            b.on_clicked(action)
            self.buttons.append(b)
        self.phase = 0.0
        self.changed()
        self.timer = self.fig.canvas.new_timer(interval=60)
        self.timer.add_callback(self.tick)
        self.timer.start()

    def settings(self):
        """Read the sliders: the star system, noise (as a fraction) and days."""
        v = {n: s.val for n, s in self.sliders.items()}
        noise, days = v.pop("noise") / 100, v.pop("days")
        return BinarySystem(**v), noise, days

    def changed(self, _=None):
        """A slider moved, so the old result no longer applies."""
        self.sweep_gen += 1
        self.sweep_running = False
        self.result, self.pending = None, None
        self.phot.clear()
        self.phot.set_title("Photometer (waiting for test)")
        self.fold.clear()
        self.fold.set_title("All orbits stacked")
        self.text.set_text("Set the sliders,\nthen press Run Test.")

    def _poll_sweep(self):
        """Apply any progress or finished results from the background sweep thread."""
        while True:
            try:
                msg = self.sweep_queue.get_nowait()
            except queue.Empty:
                break
            kind, gen = msg[0], msg[1]
            if gen != self.sweep_gen:
                continue
            if kind == "progress":
                done, total, days = msg[2], msg[3], msg[4]
                self.text.set_text(
                    f"Testing observation lengths...\n({done}/{total} done: {days} days)"
                )
            elif kind == "done":
                lengths, found, miss, best = msg[2], msg[3], msg[4], msg[5]
                self.sweep_running = False
                self.phot.clear()
                self.phot.plot(lengths, miss, "o-")
                self.phot.set_xlabel("days observed")
                self.phot.set_ylabel("temp ratio error")
                self.phot.set_title("Error against observation length")
                lines = ["days  period found  error"]
                lines += [f"{d:>4}  {p:>11.0%}  {m:.3f}" for d, p, m in zip(lengths, found, miss)]
                lines += ["", f"Observe for about {best} days." if best else
                          "Even 45 days is not reliable here."]
                self.text.set_text("\n".join(lines))

    def tick(self):
        """Runs every 60 ms: animate the stars and feed readings to the photometer."""
        self._poll_sweep()
        system, _, _ = self.settings()
        self.phase = (self.phase + 0.008) % 1
        (x1, y1, z1), (x2, y2, z2) = star_positions(system, self.phase)
        stars = [(z1, x1, y1, system.r1_frac, system.t1_k), (z2, x2, y2, system.r2_frac, system.t2_k)]
        self.sky.clear()
        for k, (z, x, y, r, temp) in enumerate(sorted(stars, key=lambda s: s[0])):
            colour = plt.cm.RdYlBu(np.clip((temp - 3000) / 6000, 0, 1))
            self.sky.add_patch(Circle((float(x), float(y)), r, color=colour, zorder=k + 1))
        self.sky.set_xlim(-1.3, 1.3); self.sky.set_ylim(-0.45, 0.45)
        self.sky.set_aspect("equal"); self.sky.set_facecolor("black")
        self.sky.set_xticks([]); self.sky.set_yticks([])
        if self.pending:                      # readings arrive on the photometer live
            t, f = self.result[0], self.result[1]
            self.pending = min(self.pending + max(len(t) // 40, 1), len(t))
            self.dots.set_data(t[:self.pending], f[:self.pending])
            if self.pending == len(t):
                self.pending = None
                self.show()
        self.fig.canvas.draw_idle()

    def run(self, _):
        """Run Test button: simulate the telescope, then let the AI analyse it."""
        system, noise, days = self.settings()
        problem = range_problem(system)
        if problem:                               # refuse instead of guessing
            self.changed()
            self.text.set_text("Outside the AI's training range:\n\n" + problem)
            return
        self.truth = system
        self.result = analyse(self.models, system, noise, days, self.rng)
        t, f = self.result[0], self.result[1]
        self.phot.clear()
        self.fold.clear()
        self.fold.set_title("All orbits stacked")
        (self.dots,) = self.phot.plot([], [], ".", ms=2)
        self.phot.set_xlim(0, days); self.phot.set_ylim(f.min() - 0.02, f.max() + 0.02)
        self.phot.set_xlabel("days"); self.phot.set_ylabel("brightness")
        self.phot.set_title("Photometer readings")
        self.text.set_text("Recording...")
        self.pending = 1

    def report(self):
        _, _, feats, out, _ = self.result
        lines = ["AI RESULT (from readings only)", "",
                 f"Period found: {feats['period']:.3f} days",
                 f"Dips: {feats['depth1']:.1%} and {feats['depth2']:.1%}", ""]
        for key, label in TARGETS.items():
            value, band = out[key]
            lines.append(f"{label}:\n  {value:.3f} +/- {band:.3f}  (90% band)")
        return lines

    def draw_fold(self):
        """Stack every orbit on top of each other so the noise averages out."""
        t, f, feats = self.result[:3]
        f = f / np.median(f)
        centres, mean = fold_and_bin(t, f, feats["period"])
        start = centres[np.argmin(mean)]                     # deepest dip goes to 0
        shift = lambda p: (p - start + 0.25) % 1 - 0.25
        order = np.argsort(shift(centres))
        self.fold.plot(shift((t / feats["period"]) % 1), f, ".", ms=1, alpha=0.25)
        self.fold.plot(shift(centres)[order], mean[order], color="black", lw=1.5)
        for x, name, depth in [(0, "deep dip", feats["depth1"]),
                               (shift(start + feats["second_dip_phase"]), "shallow dip", feats["depth2"])]:
            self.fold.annotate(f"{name}\n{depth:.1%}", (x, 1 - depth), (x, 0.5 * (1 + f.min()) - 0.02),
                               ha="center", fontsize=8, arrowprops={"arrowstyle": "->"})
        self.fold.set_xlabel("fraction of one orbit")

    def show(self):
        if not self.result[4]:
            self.text.set_text("No clear eclipse in these readings,\nso nothing can be measured.\n\n"
                               "Try more tilt or less noise.")
            return
        self.draw_fold()
        self.text.set_text("\n".join(self.report()))

    def reveal(self, _):
        if not self.result or self.pending or not self.result[4]:
            return
        true = true_values(self.truth)
        lines = self.report() + ["", "TRUE VALUES"]
        for key, label in TARGETS.items():
            value, band = self.result[3][key]
            ok = "inside band" if abs(value - true[key]) <= band else "OUTSIDE band"
            lines.append(f"{label}: {true[key]:.3f}\n  error {abs(value - true[key]):.3f}, {ok}")
        lines.append(f"Period: {self.truth.period_days:.3f} days")
        self.text.set_text("\n".join(lines))

    def how_long(self, _):
        """Run the observation-length sweep quickly in a background thread without freezing."""
        if self.sweep_running:
            return
        system, noise, _ = self.settings()
        self.changed()
        if range_problem(system):
            self.text.set_text("Outside the AI's training range:\n\n" + range_problem(system))
            return
        if eclipse_depths(system)[0] <= max(0.01, 2 * noise):
            self.text.set_text("Eclipse too weak to measure.")
            return

        gen = self.sweep_gen
        self.sweep_running = True
        self.text.set_text("Testing observation lengths...\n(0/4 done)")

        lengths = [5, 10, 20, 45]   # 4 lengths x 3 seeds = 12 runs (instead of 40)
        seeds = range(3)
        true_temp = true_values(system)["temp_ratio"]

        def worker():
            errors = []
            for idx, days in enumerate(lengths, start=1):
                if gen != self.sweep_gen:
                    return
                trials = []
                for seed in seeds:
                    if gen != self.sweep_gen:
                        return
                    r = analyse(self.models, system, noise, days, np.random.default_rng(seed))
                    period_ok = abs(r[2]["period"] / system.period_days - 1) < 0.01
                    trials.append((period_ok, abs(r[3]["temp_ratio"][0] - true_temp)))
                errors.append(np.mean(trials, axis=0))
                self.sweep_queue.put(("progress", gen, idx, len(lengths), days))

            found = [e[0] for e in errors]
            miss = [e[1] for e in errors]
            best = next((d for d, p, m in zip(lengths, found, miss)
                         if p >= 0.9 and m <= min(miss) * 1.1 + 0.002), None)
            self.sweep_queue.put(("done", gen, lengths, found, miss, best))

        threading.Thread(target=worker, daemon=True).start()

if __name__ == "__main__":
    app = App()
    plt.show()
