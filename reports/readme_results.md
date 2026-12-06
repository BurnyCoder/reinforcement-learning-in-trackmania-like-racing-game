_Results generated from `results/` by `scripts/07_make_report.py` on 2026-12-06; 31 of 116 planned runs evaluated. Training was paused on 2026-11-14; the remaining runs are postponed. Full tables: [`reports/summary.md`](reports/summary.md)._

- The generalist (PPO) (1 seed) finished 81.5 % of the 971 unseen test tracks (95 % CI 79.0 % to 83.8 %), with a success-weighted speed (SWS) of 1.214 [1.177, 1.250]; an SWS of 1.0 would mean finishing every track as fast as the scripted driver.
- On the tracks it finished, it needed 0.67 times the scripted driver's time (32.7 % less time on average).
- Its finish rate was 8.1 percentage points more than the blind control (73.3 %, 1 seed); 45.0 percentage points more than the agent trained on 1 track (36.5 %, 1 seed); 1.6 percentage points more than the PQN (79.8 %, 1 seed); 81.5 percentage points more than the untrained network (0.0 %, 10 seeds); 81.5 percentage points more than the random actions (0.0 %, 3 seeds).
- The preregistered tests of H1-H3 are not done yet: they need test results from 10 generalist seeds and 5 seeds each of the blind control and the single-track ablation (so far: generalist 1, single-track ablation (N = 1) 1, blind control 1). Preliminary readings from the seeds available, not tests:
- H1: The generalist drives unseen tracks better than the scripted driver. SWS 1.214 [1.177, 1.250]; preliminary (1 seed, track resampling only): the interval lies above 1.0, consistent with H1.
- H2: Track diversity is what generalises (the whole training pool, 48,949 tracks from 50,000 seeds, vs 1 track). SWS difference, paired on the same tracks, 0.675 [0.624, 0.727]; preliminary (1 seed per group, track resampling only): the interval lies above 0.1, consistent with H2.
- H3: The agent uses the look-ahead (generalist vs blind control). SWS difference, paired on the same tracks, 0.204 [0.164, 0.245]; preliminary (1 seed per group, track resampling only): the interval lies above 0.1, consistent with H3.
- Exploratory and not H2 itself: specialists trained on one hand-made track each finished 5.3 % to 45.2 % of the unseen test tracks (5 runs, seed 1), against 81.5 % for the generalist.
- With one seed per configuration these intervals reflect only which tracks were sampled; seed-to-seed and checkpoint-to-checkpoint variation are not in them yet, so they can be too narrow. Training was paused on 2026-11-14; not done yet and postponed: one seed of every experiment (phase 2): 14 of 25 runs evaluated, the rest postponed; imitation and hybrids (phase 4): 0 of 5 runs evaluated, the rest postponed; hyperparameter sensitivity (phase 5): 0 of 4 runs evaluated, the rest postponed; seed sensitivity (phase 6): 0 of 65 runs evaluated, the rest postponed.
- On campaign track campaign-01 the generalist (zero-shot, 1 seed) was 2.8 % slower than the specialist trained on that track (1 seed; a single run on each side, so no interval).
- On campaign track campaign-02 the generalist (zero-shot, 1 seed) was 5.5 % slower than the specialist trained on that track (1 seed; a single run on each side, so no interval).
- On campaign track campaign-03 the generalist (zero-shot, 1 seed) was 3.3 % slower than the specialist trained on that track (1 seed; a single run on each side, so no interval).
- On campaign track campaign-04 the generalist (zero-shot, 1 seed) was 7.6 % slower than the specialist trained on that track (1 seed; a single run on each side, so no interval).
- On campaign track campaign-05 the generalist (zero-shot, 1 seed) was 6.3 % slower than the specialist trained on that track (1 seed; a single run on each side, so no interval).

**Where the generalist is better or worse, in plain words** (paired on the same test tracks; "no detectable difference" means the 95 % interval includes 0):

- Against the scripted driver: higher SWS (0.216 [0.179, 0.252]), finishes fewer tracks (-18.3 [-20.8, -16.0] points); on the 790 tracks both finish it needs 0.67 times the scripted driver's time.
- Against the blind control: higher SWS (0.204 [0.164, 0.245]), finishes more tracks (+8.1 [+5.4, +11.0] points); on the 650 tracks both finish it needs 0.93 times the blind control's time.
- Against the agent trained on 1 track: higher SWS (0.675 [0.624, 0.727]), finishes more tracks (+45.0 [+41.6, +48.4] points); on the 332 tracks both finish it needs 1.02 times the agent trained on 1 track's time.
- Against the PQN: higher SWS (0.160 [0.117, 0.202]), no detectable difference in finish rate (+1.6 [-1.3, +4.6] points); on the 671 tracks both finish it needs 0.89 times the PQN's time.
- Against the untrained network: higher SWS (1.214 [1.177, 1.250]), finishes more tracks (+81.5 [+79.0, +83.8] points).
- Against the random actions: higher SWS (1.214 [1.177, 1.250]), finishes more tracks (+81.5 [+79.0, +83.8] points).
- Against the specialist (campaign-01): higher SWS (0.927 [0.880, 0.975]), finishes more tracks (+61.7 [+58.5, +64.9] points); on the 181 tracks both finish it needs 1.01 times the specialist (campaign-01)'s time.
- Against the specialist (campaign-02): higher SWS (0.902 [0.852, 0.950]), finishes more tracks (+60.5 [+57.2, +63.5] points); on the 196 tracks both finish it needs 1.03 times the specialist (campaign-02)'s time.
- Against the specialist (campaign-03): higher SWS (0.885 [0.835, 0.933]), finishes more tracks (+59.1 [+55.9, +62.3] points); on the 210 tracks both finish it needs 1.03 times the specialist (campaign-03)'s time.
- Against the specialist (campaign-04): higher SWS (1.138 [1.097, 1.178]), finishes more tracks (+76.2 [+73.5, +78.9] points); on the 48 tracks both finish it needs 1.00 times the specialist (campaign-04)'s time.
- Against the specialist (campaign-05): higher SWS (0.527 [0.477, 0.578]), finishes more tracks (+36.3 [+33.1, +39.6] points); on the 420 tracks both finish it needs 1.03 times the specialist (campaign-05)'s time.
- Against the fine-tuned specialist (campaign-01): higher SWS (0.736 [0.685, 0.787]), finishes more tracks (+49.6 [+46.3, +52.9] points); on the 296 tracks both finish it needs 1.03 times the fine-tuned specialist (campaign-01)'s time.
- Against the fine-tuned specialist (campaign-02): higher SWS (0.768 [0.716, 0.819]), finishes more tracks (+51.8 [+48.4, +55.1] points); on the 273 tracks both finish it needs 1.03 times the fine-tuned specialist (campaign-02)'s time.
- Against the fine-tuned specialist (campaign-03): higher SWS (0.578 [0.527, 0.630]), finishes more tracks (+39.2 [+35.9, +42.6] points); on the 387 tracks both finish it needs 1.03 times the fine-tuned specialist (campaign-03)'s time.
- Against the fine-tuned specialist (campaign-04): higher SWS (0.949 [0.901, 0.995]), finishes more tracks (+63.5 [+60.4, +66.6] points); on the 167 tracks both finish it needs 1.01 times the fine-tuned specialist (campaign-04)'s time.
- Against the fine-tuned specialist (campaign-05): higher SWS (0.372 [0.323, 0.422]), finishes more tracks (+26.6 [+23.4, +29.8] points); on the 509 tracks both finish it needs 1.04 times the fine-tuned specialist (campaign-05)'s time.

**Main evaluation table** (SWS = success-weighted speed, 1.0 = as fast as the scripted driver on every track; 95 % two-level bootstrap intervals over seeds and tracks):

| Configuration | Role | Seeds | Test SWS [95 % CI] | Test finished | OOR SWS [95 % CI] | OOR finished | Campaign SWS [95 % CI] | Campaign finished | Val SWS [95 % CI] | Val finished | Train SWS [95 % CI] | Train finished |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CEM planner | Reference | 1 | — | — | — | — | 1.551 [1.409, 1.726] | 100.0 % | — | — | — | — |
| Scripted driver | Reference | 1 | 0.998 [0.995, 1.000] | 99.8 % | 1.000 [1.000, 1.000] | 100.0 % | 1.000 [1.000, 1.000] | 100.0 % | 1.000 [1.000, 1.000] | 100.0 % | 0.999 [0.997, 1.000] | 99.9 % |
| Random actions | Control | 3 | 0.000 [0.000, 0.000] | 0.0 % | 0.000 [0.000, 0.000] | 0.0 % | 0.000 [0.000, 0.000] | 0.0 % | 0.000 [0.000, 0.000] | 0.0 % | 0.000 [0.000, 0.000] | 0.0 % |
| Untrained network | Control | 10 | 0.000 [0.000, 0.000] | 0.0 % | 0.000 [0.000, 0.000] | 0.0 % | 0.000 [0.000, 0.000] | 0.0 % | 0.000 [0.000, 0.000] | 0.0 % | 0.000 [0.000, 0.000] | 0.0 % |
| Blind control | Control | 1 | 1.010 [0.971, 1.048] | 73.3 % | 0.605 [0.506, 0.703] | 43.9 % | 1.443 [1.321, 1.590] | 100.0 % | 1.003 [0.913, 1.086] | 72.6 % | 1.008 [0.970, 1.046] | 73.2 % |
| Generalist (PPO) [pilot, seed 0] | Main method | 1 | 1.199 [1.160, 1.237] | 80.2 % | 0.788 [0.678, 0.899] | 52.4 % | 1.596 [1.447, 1.799] | 100.0 % | 1.242 [1.159, 1.319] | 82.7 % | 1.234 [1.198, 1.269] | 82.6 % |
| Generalist (PPO) | Main method | 1 | 1.214 [1.177, 1.250] | 81.5 % | 0.875 [0.769, 0.982] | 57.8 % | 1.590 [1.451, 1.783] | 100.0 % | 1.236 [1.153, 1.315] | 82.7 % | 1.250 [1.214, 1.283] | 83.9 % |
| PQN | Baseline algorithm | 1 | 1.054 [1.020, 1.086] | 79.8 % | 0.725 [0.631, 0.820] | 55.1 % | 1.391 [1.270, 1.517] | 100.0 % | 1.034 [0.956, 1.109] | 78.2 % | 1.052 [1.019, 1.085] | 79.7 % |
| Trained on 1 track | Ablation | 1 | 0.539 [0.495, 0.583] | 36.5 % | 0.214 [0.142, 0.291] | 14.4 % | 0.584 [0.000, 1.184] | 40.0 % | 0.508 [0.408, 0.607] | 34.0 % | 0.499 [0.455, 0.545] | 33.5 % |
| Specialist (campaign-01) [pilot, seed 0] | Specialist | 1 | — | — | — | — | 0.306 [0.000, 0.918] | 20.0 % | 0.188 [0.123, 0.260] | 13.2 % | — | — |
| Specialist (campaign-01) | Specialist | 1 | 0.286 [0.250, 0.323] | 19.8 % | — | — | 0.577 [0.000, 1.188] | 40.0 % | — | — | — | — |
| Specialist (campaign-02) | Specialist | 1 | 0.312 [0.274, 0.351] | 21.0 % | — | — | 0.312 [0.000, 0.937] | 20.0 % | — | — | — | — |
| Specialist (campaign-03) | Specialist | 1 | 0.329 [0.291, 0.367] | 22.3 % | — | — | 0.290 [0.000, 0.870] | 20.0 % | — | — | — | — |
| Specialist (campaign-04) | Specialist | 1 | 0.076 [0.056, 0.096] | 5.3 % | — | — | 0.424 [0.000, 1.271] | 20.0 % | — | — | — | — |
| Specialist (campaign-05) | Specialist | 1 | 0.687 [0.640, 0.735] | 45.2 % | — | — | 0.648 [0.000, 1.332] | 40.0 % | — | — | — | — |
| Fine-tuned specialist (campaign-01) | Specialist | 1 | 0.478 [0.435, 0.523] | 31.8 % | — | — | 0.586 [0.000, 1.196] | 40.0 % | — | — | — | — |
| Fine-tuned specialist (campaign-02) | Specialist | 1 | 0.446 [0.403, 0.490] | 29.7 % | — | — | 0.892 [0.278, 1.507] | 60.0 % | — | — | — | — |
| Fine-tuned specialist (campaign-03) | Specialist | 1 | 0.636 [0.589, 0.684] | 42.2 % | — | — | 0.971 [0.292, 1.651] | 60.0 % | — | — | — | — |
| Fine-tuned specialist (campaign-04) | Specialist | 1 | 0.265 [0.229, 0.301] | 17.9 % | — | — | 0.424 [0.000, 1.271] | 20.0 % | — | — | — | — |
| Fine-tuned specialist (campaign-05) | Specialist | 1 | 0.842 [0.794, 0.890] | 54.9 % | — | — | 1.057 [0.307, 1.808] | 60.0 % | — | — | — | — |

**Side by side: the generalist against each baseline, control, ablation and specialist**

| Generalist vs | Seeds (generalist / other) | SWS difference [95 % CI] | Generalist's SWS is | Finish-rate difference [95 % CI] | Generalist's finish rate is | Time ratio where both finish | Tracks both finish | IQM generalist | IQM other | P(generalist > other) |
|---|---|---|---|---|---|---|---|---|---|---|
| Scripted driver | 1 / 1 | 0.216 [0.179, 0.252] | better | -18.3 [-20.8, -16.0] points | worse | 0.673 | 790 | 1.464 | 1.000 | 0.815 |
| Blind control | 1 / 1 | 0.204 [0.164, 0.245] | better | +8.1 [+5.4, +11.0] points | better | 0.927 | 650 | 1.464 | 1.291 | 0.874 |
| Trained on 1 track | 1 / 1 | 0.675 [0.624, 0.727] | better | +45.0 [+41.6, +48.4] points | better | 1.015 | 332 | 1.464 | 0.318 | 0.604 |
| PQN | 1 / 1 | 0.160 [0.117, 0.202] | better | +1.6 [-1.3, +4.6] points | no detectable difference | 0.886 | 671 | 1.464 | 1.295 | 0.854 |
| Untrained network | 1 / 10 | 1.214 [1.177, 1.250] | better | +81.5 [+79.0, +83.8] points | better | — | 0 | 1.464 | 0.000 | 0.907 |
| Random actions | 1 / 3 | 1.214 [1.177, 1.250] | better | +81.5 [+79.0, +83.8] points | better | — | 0 | 1.464 | 0.000 | 0.907 |
| Specialist (campaign-01) | 1 / 1 | 0.927 [0.880, 0.975] | better | +61.7 [+58.5, +64.9] points | better | 1.008 | 181 | 1.464 | 0.000 | 0.772 |
| Specialist (campaign-02) | 1 / 1 | 0.902 [0.852, 0.950] | better | +60.5 [+57.2, +63.5] points | better | 1.026 | 196 | 1.464 | 0.000 | 0.720 |
| Specialist (campaign-03) | 1 / 1 | 0.885 [0.835, 0.933] | better | +59.1 [+55.9, +62.3] points | better | 1.029 | 210 | 1.464 | 0.000 | 0.693 |
| Specialist (campaign-04) | 1 / 1 | 1.138 [1.097, 1.178] | better | +76.2 [+73.5, +78.9] points | better | 0.998 | 48 | 1.464 | 0.000 | 0.877 |
| Specialist (campaign-05) | 1 / 1 | 0.527 [0.477, 0.578] | better | +36.3 [+33.1, +39.6] points | better | 1.035 | 420 | 1.464 | 0.584 | 0.473 |
| Fine-tuned specialist (campaign-01) | 1 / 1 | 0.736 [0.685, 0.787] | better | +49.6 [+46.3, +52.9] points | better | 1.031 | 296 | 1.464 | 0.190 | 0.605 |
| Fine-tuned specialist (campaign-02) | 1 / 1 | 0.768 [0.716, 0.819] | better | +51.8 [+48.4, +55.1] points | better | 1.030 | 273 | 1.464 | 0.128 | 0.627 |
| Fine-tuned specialist (campaign-03) | 1 / 1 | 0.578 [0.527, 0.630] | better | +39.2 [+35.9, +42.6] points | better | 1.032 | 387 | 1.464 | 0.491 | 0.512 |
| Fine-tuned specialist (campaign-04) | 1 / 1 | 0.949 [0.901, 0.995] | better | +63.5 [+60.4, +66.6] points | better | 1.009 | 167 | 1.464 | 0.000 | 0.782 |
| Fine-tuned specialist (campaign-05) | 1 / 1 | 0.372 [0.323, 0.422] | better | +26.6 [+23.4, +29.8] points | better | 1.038 | 509 | 1.464 | 0.878 | 0.375 |

All on the test set, paired on the same tracks: differences are generalist minus the other driver, with 95 % two-level bootstrap intervals (one track resample shared by both); "better" or "worse" means the interval excludes 0 (with one seed on a side, the interval reflects only which tracks were sampled). Time ratio: generalist time / other time, averaged over the tracks both finish (below 1 = the generalist is faster).

With one seed on either side, P(generalist > other) is close to the share of tracks on which the generalist scores higher (ties, mostly tracks neither finishes, count one half); it says nothing about seed-to-seed variation.

**Preregistered hypotheses:**

|  | Hypothesis | Tested quantity | Seeds (have/required) | Estimate [95 % CI] | Test statistic | p (one-sided) | p (Holm) | Decision | Preliminary reading (not a test) |
|---|---|---|---|---|---|---|---|---|---|
| H1 | The generalist drives unseen tracks better than the scripted driver | SWS > 1.0 | generalist 1/10 | 1.214 [1.177, 1.250] (preliminary) | — | — | — | **not yet tested** | preliminary (1 seed, track resampling only): the interval lies above 1.0, consistent with H1 |
| H2 | Track diversity is what generalises (the whole training pool, 48,949 tracks from 50,000 seeds, vs 1 track) | SWS difference > 0.1 | generalist 1/10, size-1 1/5 | 0.675 [0.624, 0.727] (preliminary) | — | — | — | **not yet tested** | preliminary (1 seed per group, track resampling only): the interval lies above 0.1, consistent with H2 |
| H3 | The agent uses the look-ahead (generalist vs blind control) | SWS difference > 0.1 | generalist 1/10, blind 1/5 | 0.204 [0.164, 0.245] (preliminary) | — | — | — | **not yet tested** | preliminary (1 seed per group, track resampling only): the interval lies above 0.1, consistent with H3 |

![SWS and finish rate on the test set (971 tracks), mean over seeds with 95 % two-level bootstrap intervals (10,000 resamples of seeds and tracks); n = number of seeds. With one seed the interval reflects track sampling only.](reports/figures/sws_by_method.png)

*SWS and finish rate on the test set (971 tracks), mean over seeds with 95 % two-level bootstrap intervals (10,000 resamples of seeds and tracks); n = number of seeds. With one seed the interval reflects track sampling only.*

![Finishing time on each campaign track: small marks are single seeds, large marks the mean over finishing seeds, x marks runs that did not finish (DNF); the black bar is the scripted driver's reference time. Specialists are scored on their own track; the generalist zero-shot.](reports/figures/specialists_campaign.png)

*Finishing time on each campaign track: small marks are single seeds, large marks the mean over finishing seeds, x marks runs that did not finish (DNF); the black bar is the scripted driver's reference time. Specialists are scored on their own track; the generalist zero-shot.*

![Training-set-size ablation: score (top) and train-test gap (bottom) against the number of training tracks; the largest value is the generalist trained on the whole pool. Mean over seeds (n per point) with 95 % two-level bootstrap intervals.](reports/figures/training_set_size.png)

*Training-set-size ablation: score (top) and train-test gap (bottom) against the number of training tracks; the largest value is the generalist trained on the whole pool. Mean over seeds (n per point) with 95 % two-level bootstrap intervals.*

![Finish rate by track feature on the test set: jumps counted per track, banking and height range split into tertiles of that set (ranges in the labels). Mean over seeds and tracks in each bin with 95 % two-level bootstrap intervals. Secondary, descriptive analysis.](reports/figures/finish_by_feature.png)

*Finish rate by track feature on the test set: jumps counted per track, banking and height range split into tertiles of that set (ranges in the labels). Mean over seeds and tracks in each bin with 95 % two-level bootstrap intervals. Secondary, descriptive analysis.*

**Training curves of the generalist** (episode return and finish rate during training, and validation SWS, against training steps):

![Training curves of Generalist (PPO); one line per seed (seeds 1). Return and finish rate are over training episodes (standing and random starts); validation SWS is the evaluator's score on the validation tracks.](reports/figures/curves_generalist.png)

*Training curves of Generalist (PPO); one line per seed (seeds 1). Return and finish rate are over training episodes (standing and random starts); validation SWS is the evaluator's score on the validation tracks.*

**One concrete input and output:** what `generalist/seed0` (Generalist (PPO) [pilot, seed 0]) sees, which keys it chooses, and what the scripted driver would press in the same state.

![One concrete input and output: generalist/seed0 on campaign-04, re-run through the evaluator with its inputs and outputs recorded (a demonstration, not a scored run). It reproduces the official run tick for tick. Top: at 25 %, 50 % and 75 % of the run, the 20 centreline points it sees ahead in its own frame (input; one every 6 m, the car is the triangle) and its probabilities for the three steering and three pedal keys (output; filled bars = the keys it takes, triangles = the keys the scripted driver would press in the same state). Bottom: speed against distance driven, from the official replays. Over the whole run it pressed the same steering key as the scripted driver on 27.2 % and the same pedal key on 16.2 % of the 426 steps (both keys on 4.7 %). Low agreement is expected: in these states the scripted driver would brake on 81.7 % of the steps, because the policy drives faster than the scripted driver's speed profile, and a key only turns the front wheels towards its side at a limited rate, so different keys can give the same steering (with the wheels turned well to the right, left and none straighten them equally, and the scripted driver then reports left). The scripted driver is a reference, not ground truth: the trained policy is faster.](reports/figures/io_example.png)

*One concrete input and output: generalist/seed0 on campaign-04, re-run through the evaluator with its inputs and outputs recorded (a demonstration, not a scored run). It reproduces the official run tick for tick. Top: at 25 %, 50 % and 75 % of the run, the 20 centreline points it sees ahead in its own frame (input; one every 6 m, the car is the triangle) and its probabilities for the three steering and three pedal keys (output; filled bars = the keys it takes, triangles = the keys the scripted driver would press in the same state). Bottom: speed against distance driven, from the official replays. Over the whole run it pressed the same steering key as the scripted driver on 27.2 % and the same pedal key on 16.2 % of the 426 steps (both keys on 4.7 %). Low agreement is expected: in these states the scripted driver would brake on 81.7 % of the steps, because the policy drives faster than the scripted driver's speed profile, and a key only turns the front wheels towards its side at a limited rate, so different keys can give the same steering (with the wheels turned well to the right, left and none straighten them equally, and the scripted driver then reports left). The scripted driver is a reference, not ground truth: the trained policy is faster.*
