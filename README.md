# Eclipsing Binary Test Bench

## Problem
Astronomers work out properties of binary stars from dips in brightness, but real stars have no
answer key. We simulate systems whose true values we know, and measure how accurate the estimates
are and how long a system must be observed.

**Users:** students and researchers testing a light-curve analysis method.
**Input:** noisy brightness readings. **Output:** temperature ratio, radius ratio, tilt, each with a band.
**Success targets:** temperature ratio error below 0.08; true value inside the band about 90 % of the time;
neural network beats the physics formula and, where possible, linear regression.
**Assumptions:** two stars, uniform discs, random noise, visible eclipses, star 2 cooler and smaller.

## Run
    pip install -r requirements.txt
    python train.py    # once; creates binary_stars.db and model.pkl
    python app.py      # live demo (needs a desktop window)

## Flow
| File | Job |
|---|---|
| simulator.py | Orbit physics and noisy telescope readings |
| features.py | Finds the period, folds the readings, measures the two dips |
| train.py | 2500 simulations, 70/30 split, neural networks, baselines, database |
| app.py | Sliders, photometer, Run Test, Reveal truth, observation length |

## Why AI
The formula T_cool/T_hot = (shallow depth / deep depth)^0.25 is only a rough guide: it ignores
partial and eccentric eclipses. A small neural network can combine all the measurements.
`train.py` compares it with guessing the average and with linear regression (table `model_comparison`).
Result: it beats linear regression on temperature ratio (0.073 vs 0.080) and tilt (2.60 vs 2.89),
but not on radius ratio (0.134 vs 0.131).

## Limits
Simulated data only, not tested on real telescopes. Radius ratio is weak. Observation length is
estimated from a small number of trials.

## AI help
Claude (Anthropic) was used to help write and simplify the code.
