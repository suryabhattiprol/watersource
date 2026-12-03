# Watersource voiceover script

Read aloud at a relaxed pace. About 2 minutes 30 seconds in total, under the 3 minute limit. Timestamps are where each scene starts.

**0:00 Scene 1, the problem (map of the world, nothing clicked)**
Around two billion people still lack safely managed drinking water. Wells and taps break, and they can stay broken for months because nobody who could fix them knows. A repair team has limited time, so which water point should it check first?

**0:25 Scene 2, what it is (map, then turn on Failure risk)**
This is Watersource, an open map I built for UN Sustainable Development Goal 6. It shows 23,014 water points: 9,638 surveyed rural points from the Water Point Data Exchange, and 13,376 city points from OpenStreetMap. When I turn on Failure risk, each surveyed point is colored by how likely it is to be reported non-functional. Grey hollow dots lack enough information, so I do not guess.

**0:55 Scene 3, a point (zoom to Nigeria, open Okene)**
Here in Nigeria I open a point. The model estimates a 55% chance it is non-functional, shows a Weak confidence badge, and lists the top three factors pushing that number up or down. This score is out-of-fold, which means the model never saw this point, or anything near it, during training.

**1:20 Scene 4, What-if and priority (What-if form, then Repair priority tab)**
The What-if form re-scores the point right in the browser when I change the management or technology. It is labeled a model estimate, not a measurement. The Repair priority tab ranks scored points by risk times the people served, and clicking a row jumps to that point.

**1:45 Scene 5, how I built it (Methodology tab, scroll the table and calibration plot)**
The part I care most about is honesty. I trained a LightGBM model on 9,575 labeled points in 19 countries. I audited it for leakage, and I tested it by holding out whole grid cells, not random rows, because nearby points look alike. I calibrated the probabilities, and the model runs in the browser, checked against the Python version.

**2:10 Scene 6, the honest result (point at the model comparison table)**
The result is modest. The spatial AUC is 0.673, with an interval from 0.559 to 0.765. On countries the model has never seen, it is close to chance, at 0.518. A random split would have scored 0.926, but that number is inflated by leakage, so I show it only as a warning.

**2:30 Scene 7, next steps and close (back to the map)**
Next, I want more features, validation on newly surveyed points, field partners to check flagged wells, and a real backend in place of the simulated votes. Watersource is a starting point for deciding where to look first, not a final answer. Code and link are in the description. Thank you.
