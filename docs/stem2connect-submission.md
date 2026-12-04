# STEM2Connect AI Hackathon: Watersource submission (draft for Surya to review)

Deadline shown on Devpost: Fri Dec 4, 2026, 10:45 PM CST (late submission deadline). Required items: public GitHub repo with README (done, see below), demo video of 6 minutes or less on YouTube or Vimeo (public or unlisted), project description (name, problem, how it uses AI, what you learned), one primary track, all team members. Submissions missing any item are not judged.

## Form fields

**Project name:** Watersource

**Primary track:** Sustainability (UN SDG 6, clean water). Backup choice if you prefer: Community Impact.

**Tagline:** An open water-point map that flags which wells and pumps are most likely to be broken, and says plainly how much to trust that.

**Links:** Live app https://watersource-ecru.vercel.app and repo https://github.com/suryabhattiprol/watersource

**Built with:** LightGBM, scikit-learn, pandas, MapLibre GL JS, OpenFreeMap, Esri World Imagery, Water Point Data Exchange (WPdx+), OpenStreetMap, Vercel, Claude Code

**Team:** solo, Surya

## Project description (paste into Devpost; edit anything that is not true for you)

### The problem
Around 2 billion people still lack safely managed drinking water. Many communities have a well or tap, but water points break and can stay broken for months because the people who could fix them do not know which ones are down. Repair crews have limited time and no cheap way to decide where to look first. Watersource works toward UN SDG 6, target 6.1.

### What it does
Watersource puts 23,014 water points on one map: 9,638 surveyed rural points from the Water Point Data Exchange and 13,376 city points from OpenStreetMap. A machine-learning layer estimates, for each surveyed point, the chance it is reported non-functional. You can open a point to see the risk, the top three factors behind it and a confidence note, try a What-if form that re-scores it in the browser, and open a Repair priority list that ranks points by risk times the people served. A Methodology page shows every metric, the calibration plot and the limitations.

### How it uses AI
- A LightGBM model trained on 9,575 labelled survey points in 19 countries, compared against logistic regression and simple baselines.
- Evaluation holds out whole one-degree grid cells instead of random rows, because nearby points look alike. I also ran a leakage audit: adding country and publisher as features would lift AUC to 0.913, and a random split gives 0.926, but those numbers reflect shortcuts, so they are only shown as a warning and never used.
- The shipped model reaches a spatial AUC of 0.673 (95% CI 0.559 to 0.765). On countries it has never seen it is close to chance (mean per-country AUC 0.518). The app says so plainly: it is a screening aid, not a verdict.
- The model is exported to JSON and scored in the browser, parity-tested against the Python version.

### AI tools I used and what they did
Claude Code (Anthropic's coding agent) assisted me in building this. It helped write and debug the code, scripts and documentation for the WPdx data enrichment, the leakage audit, the model training and evaluation, the browser scorer, the map risk layer, the repair priority list, the What-if form and the Methodology page, and it helped with deployment. I set the goals and the rules (report honest numbers, never fake metrics, keep the original project untouched), and I reviewed the results and the live site.

### What already existed and what is new
Already existed: my earlier SDG 6 water map prototype, built for a different hackathon (the status map, population impact view, analytics, QR stickers, the 23,014-point data samples and simulated demo votes). New in Watersource: the WPdx feature enrichment, the leakage audit, the spatially validated LightGBM risk model with calibration and honest metrics, the browser scorer and parity tests, the Failure risk layer, the Repair priority ranking, point explanations and the What-if form, and the Methodology and Limitations page.

### What I learned (draft, rewrite in your own words)
- A random train/test split gave 0.926 AUC but holding out whole grid cells gave 0.673, so a flattering number can hide leakage. Choosing the evaluation matters as much as choosing the model.
- Some countries in the survey data are almost entirely one label, so country and publisher act as shortcuts. I learned to audit features before trusting a score.
- A modest result is still worth publishing if it is measured honestly, and the interface should say what the model cannot do.
- I learned how to calibrate probabilities, build the same model in Python and JavaScript, and check that they agree.

### What I would do next
More features (rainfall, time since last repair), validation on newly surveyed points, field verification partners such as district water offices, testing transfer to new countries, and replacing the simulated community votes with a real backend.

## Demo video (6 minutes or less, YouTube or Vimeo, public or unlisted)

You are recording your own voiceover. Use the Arbiter script in `docs/voiceover-script.md` as scenes 1 to 7 (about 2:30). For this hackathon add one extra scene at the end, about 30 seconds, because judges score "Use of AI" and "Learning and Growth":

**Scene 8, AI and what I learned (add before the closing line):**
"I built this with Claude Code, an AI coding assistant that wrote most of the code while I set the goals and checked the results. The biggest thing I learned is that a score is only as good as how you test it: a random split said 0.93, honest testing said 0.67, and I would rather show you the real number."

Total with scene 8 is about 3:00. If you want a single video for both hackathons, it can be the same file as long as it stays at 3 minutes or less (Arbiter's limit); otherwise export a second copy for this one.

## Checklist before submitting
1. README has AI tools, previously built work, how to run (added; commit and push it).
2. Video recorded, uploaded to YouTube or Vimeo as Public or Unlisted, link ready.
3. Devpost: Create project, paste fields above, pick track, add video link and repo link, upload 3 to 5 screenshots from `docs/screenshots/`, confirm team, click Submit before 10:45 PM CST.
4. If you are under 18, check the rules: you need a parent or guardian's permission to participate.
