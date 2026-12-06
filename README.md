# RacingMania

**An original 3D time-attack racing game for the browser, and reinforcement-learning drivers trained on a tested GPU port of its own car physics.**

**▶ Play it in your browser: <https://burnycoder.github.io/reinforcement-learning-in-trackmania-like-racing-game/>** (results explorer: [results.html](https://burnycoder.github.io/reinforcement-learning-in-trackmania-like-racing-game/results.html))

RacingMania is a small racing game in the time-attack genre popularised by TrackMania: one car, a road with hills, banked turns and jumps floating in the sky, checkpoints, medals, ghosts and instant restarts. It copies none of TrackMania's tracks, art or code. You can play it in the browser with the keyboard and race against AI drivers.

## At a glance

- **What:** a browser racing game ([three.js](https://threejs.org/) graphics, [cannon-es](https://github.com/pmndrs/cannon-es) physics) and reinforcement-learning (RL) drivers trained on a PyTorch port of the same car physics. You can race them, watch them drive live, or replay their official evaluation runs.
- **Why:** The research question is whether one policy, trained with PPO ([Schulman et al. 2017](https://arxiv.org/abs/1707.06347)) on tens of thousands of procedurally generated tracks, can drive tracks it has never seen, and how it compares with a classical scripted driver and with specialists trained on a single track. The hypotheses, metric and analysis were [preregistered](reports/preregistration.md) before any model was trained.
- **How it works:** a seeded generator builds tracks; a hand-written scripted driver certifies each track and sets its reference time; thousands of cars train in parallel on one GPU with PPO; the trained policy is exported to ONNX and drives in the browser. In more depth: [In plain words and for experts](#in-plain-words-and-for-experts).
- **Method:** an actor-critic network (two hidden layers of 256 tanh units) that sees its own motion and the road ahead and presses keyboard keys; the reward is metres of progress along the road; the score is the success-weighted speed (SWS) on held-out tracks, where 1.0 means as fast as the scripted driver. It is compared with the scripted driver, a CEM planner, a blind control, an agent trained on one track, single-track specialists, PQN, an untrained network and random actions. Details: [Method](#method).
- **What is new:** one tested physics implementation shared by a playable game and a GPU training simulator, and a preregistered test of generalisation to unseen car tracks ([What is new here](#what-is-new-here)).
- **Features:** a playable game with medals, ghosts and AI drivers; a GPU simulator with tick-by-tick parity tests; PPO and PQN; one-command reports, paper and results website ([full list](#features)).
- **Technologies:** Python, PyTorch, `torch.compile`, ONNX, three.js and cannon-es ([full list](#technologies)).
- **Status:** training is paused; part of the preregistered run matrix is evaluated, so every result below is preliminary ([Status](#status), [To-do](#to-do)).

### Highlights: what works and what does not

<!-- HIGHLIGHTS:START -->
**What works**

- On the 971 unseen test tracks the generalist finished 81.5 % (95 % CI 79.0 % to 83.8 %) with a success-weighted speed (SWS) of 1.214 [1.177, 1.250]; 1.0 means the scripted driver's reference time on every track (the scripted driver itself scores 0.998 in its official evaluation). Where it finishes, it needs 0.67 times the scripted driver's time.
- Zero-shot, it finished all 5 hand-made campaign tracks, which no generalist trains on; it was 2.8 % to 7.6 % slower than the specialist trained on each of them (one run each).
- Its SWS on 1,000 of its own training tracks (1.250) and on the unseen test tracks (1.214) differ by 0.036 [-0.015, 0.086], less than the 0.1 SWS margin of the preregistered H2 and H3, so there is no sign that it only memorised its training tracks.
- On out-of-range tracks with longer jumps than in training it finished 79.5 % (95 % CI 68.2 % to 90.9 %, 44 tracks).
- Preliminary H2, track diversity is what generalises (the whole training pool, 48,949 tracks from 50,000 seeds, vs 1 track): SWS difference 0.675 [0.624, 0.727] on the same tracks, against a margin of 0.1.
- Preliminary H3, the agent uses the look-ahead (generalist vs blind control): SWS difference 0.204 [0.164, 0.245] on the same tracks, against a margin of 0.1.

**What does not work**

- It did not finish 18.5 % of the unseen test tracks; 99.4 % of the runs it did not finish ended by falling off the road.
- On out-of-range tracks with tighter turns than any training track it finished only 17.4 % (95 % CI 6.5 % to 28.3 %, 46 tracks), against 81.5 % on the test tracks.
- Trained on a single generated track instead of the whole pool, the same recipe finishes its own training track in 0.61 times the scripted driver's time but finished 36.5 % of the unseen test tracks (1 seed), against 81.5 % for the generalist.
- Specialists trained on one hand-made track each finished 5.3 % to 45.2 % of the unseen test tracks (5 runs); 94.5 % to 99.5 % of the runs they did not finish ended by falling off the road.
- Fine-tuning the generalist on one hand-made track lowered its finish rate on the unseen test tracks from 81.5 % to between 17.9 % and 54.9 % (5 runs).

_Preliminary: 1 seed per trained configuration, so the intervals reflect only which tracks were sampled, not seed-to-seed variation; the preregistered tests of H1-H3 have not run yet. Training was paused on 2026-11-14. Generated from `results/` by `scripts/07_make_report.py` on 2026-12-06; all numbers and tables: [Results](#results)._

<!-- HIGHLIGHTS:END -->

**Learned by reinforcement learning alone.** The trained AI drivers below learned with PPO from a reward for metres of progress along the road and nothing else: no human or scripted demonstrations, no imitation learning, no reward terms or start states taken from the scripted driver, and no hand-written driving rules in the policy, which is a small neural network (2 × 256 units) that picks keys from what it observes. The scripted driver is used only to check that a generated track can be finished and as the yardstick for the score. The agent does observe the road ahead as exact track data from the game, not as pixels. Imitation and hybrids with the scripted driver are a separate, later phase (phase 4) that has not run yet. Each run's settings are recorded in `results/<run>/run.json` (reward scale 0.1 per metre, hint weight 0, no scripted starts); the experiment files in `configs/experiments/` show the one kind of warm start used so far: the fine-tuned specialists start from the weights of the RL-trained `generalist/seed1`.

## The whole project in one picture

**For an X/Twitter post** (1600 × 900 px):

![The whole project in one image: the question, the game, the success-weighted speed of every main configuration on unseen test tracks with 95 % intervals, and what works and what does not](reports/figures/summary_social.png)

**As a NeurIPS poster** (140 cm × 90 cm landscape, the [NeurIPS 2026 main-conference size](https://neurips.cc/Conferences/2026/PosterInstructions); click for full resolution):

[![The whole project as a conference poster: question, method, network, protocol, results, hypotheses, specialists, failures and status](reports/figures/summary_poster.png)](reports/figures/summary_poster.png)

Both images are drawn by [`src/racingmania/report/posters.py`](src/racingmania/report/posters.py) when `scripts/07_make_report.py` runs; every number in them comes from the result files.

## Architecture

![System overview: seeded, certified tracks feed a batched PyTorch port of the game's car physics, where PPO trains thousands of cars in parallel; the evaluator scores the final checkpoint against the scripted driver; one script turns the result files into every table, figure and report; the browser game runs the same physics and the exported policy](reports/figures/diagram_system.png)

![Network architecture: the 160-number observation, the running normaliser, separate actor and critic MLPs (160 → 256 → 256 tanh), the actor's two 3-way categorical heads and the critic's value, with parameter counts; the parts in the browser's ONNX graph are outlined in green](reports/figures/diagram_architecture.png)

The diagram is drawn by [`src/racingmania/report/diagrams.py`](src/racingmania/report/diagrams.py) from the sizes in [`env/obs.py`](src/racingmania/env/obs.py) and [`rl/ppo.py`](src/racingmania/rl/ppo.py), so it changes with the code.

The graph of the code modules is in [Code architecture and data flow](#code-architecture-and-data-flow).

## The game

**Track menu.** Pick a track on the left (five hand-made campaign tracks, then held-out tracks no agent trained on). The track's panel shows your best time, the medal targets and the AI drivers table: every network and recorded official run, best time on this track first, with its medal, whether it was trained on this track, and a ghost toggle. The chosen driver is the one you race (Race vs AI), watch live (Watch AI) or replay (Watch replay).

![RacingMania track menu: track list, medal targets and the AI drivers table sorted by time](docs/images/menu.png)

**Racing.** The chase camera on campaign track 1, with the timer, checkpoint count, speed, and the ghost of your best run (the grey car) ahead.

![RacingMania in the browser](docs/images/game.png)

**Results explorer.** The [results explorer](https://burnycoder.github.io/reinforcement-learning-in-trackmania-like-racing-game/results.html) is an interactive page built from the same result files. It has tabs for an overview (headline results, hypotheses and a glossary), run status, method comparison (choose the track set and metric), training curves, the training-set size and per-track results. Its "Compare methods" tab:

[![Results explorer, Compare methods tab: success-weighted speed of every configuration on the unseen test tracks with 95 % intervals, coloured by role](docs/images/results-explorer.png)](https://burnycoder.github.io/reinforcement-learning-in-trackmania-like-racing-game/results.html)

<!-- VIDEOS:START -->
## Videos

Each clip replays an official evaluation run in the browser game: the car states the evaluator recorded while scoring the run, shown by the game's renderer ("Watch replay"). Each clip is chosen by a fixed rule from the official evaluation and labelled with its result; click a clip for the full-resolution MP4. In the game the trained policies also drive live ("Watch AI", "Race vs AI"), where the browser's 64-bit physics can make a long lap differ slightly from the official 32-bit GPU run. Generated by `scripts/11_record_videos.py` from `docs/videos/clips.yaml` and `results/<run>/eval_*.csv`.

### Positive results

#### 1. Best specialist lap

[![Best specialist lap: specialist-campaign-01-seed0 on campaign-01](docs/videos/specialist-campaign-01-seed0_campaign-01.gif)](docs/videos/specialist-campaign-01-seed0_campaign-01.mp4)

- **What you see:** The specialist has driven only this one track during training, so it knows every corner. Watch it accelerate hard from the start, hold high speed on the straights, keep its speed through the bends by staying close to the edge, and take the jump without slowing down. Only two runs evaluated so far were faster here, by a few hundredths of a second, both trained on another hand-made track (campaign-05), but what it learned is how to drive this one track: on tracks with a different layout it mostly falls off (see the results).
- **Model:** `specialist-campaign-01/seed0`: PPO, trained by reinforcement learning for 200 million agent steps on campaign-01 only (seed 0, 0.3 h on one GPU).
- **Map:** First Flight (`campaign-01`), a hand-made campaign track, 628 m long with 1 jump and up to 6° of banking; the track this model was trained on.
- **Evaluation:** official evaluation in `results/specialist-campaign-01/seed0/eval_campaign.csv` (standing start, most probable action, final checkpoint): finished in 19.71 s; the scripted driver needs 30.17 s, so this is 1.53× its speed. The clip replays this run.
- **Why this clip:** chosen by a fixed rule as its only finished campaign track in its official evaluation.

#### 2. Best generalist lap on a hand-made track it never saw in training: it generalized

[![Best generalist lap on a hand-made track it never saw in training: it generalized: generalist-seed0 on campaign-04](docs/videos/generalist-seed0_campaign-04.gif)](docs/videos/generalist-seed0_campaign-04.mp4)

- **What you see:** This is generalization: driving well on a track the model never saw in training. The generalist learned on tens of thousands of generated tracks and never on these hand-made ones, which were designed separately. It reads the road ahead, picks a speed for each bend, and laps this track in about half the scripted driver's time. On the specialist's own track it is only slightly slower than the specialist (see the results). Compare clip 7 among the negative results: the specialist on this same track.
- **Model:** `generalist/seed0`: PPO, trained by reinforcement learning for 1 billion agent steps on 48,949 generated training tracks (seed 0, 1.3 h on one GPU).
- **Map:** Technical (`campaign-04`), a hand-made campaign track, 666 m long with no jumps and up to 5° of banking; this model never saw it during training.
- **Evaluation:** official evaluation in `results/generalist/seed0/eval_campaign.csv` (standing start, most probable action, final checkpoint): finished in 21.27 s; the scripted driver needs 42.52 s, so this is 2.00× its speed. The clip replays this run.
- **Why this clip:** chosen by a fixed rule as the highest-scoring finished track of the 5 campaign tracks it finished in its official evaluation.

#### 3. Best generalist lap on a held-out generated track it never saw in training: it generalized

[![Best generalist lap on a held-out generated track it never saw in training: it generalized: generalist-seed0 on test-2000747](docs/videos/generalist-seed0_test-2000747.gif)](docs/videos/generalist-seed0_test-2000747.mp4)

- **What you see:** Generalization again, now on a generated track from the held-out test seeds: the same kind of track as in training, but never this one, driven from the standing start to the finish. Watch it slow down for each bend, keep to the inside half of the road through it and accelerate out again, using only what it sees of the road ahead. Compare it with the next clip, the scripted driver on the same track.
- **Model:** `generalist/seed0`: PPO, trained by reinforcement learning for 1 billion agent steps on 48,949 generated training tracks (seed 0, 1.3 h on one GPU).
- **Map:** Unseen test track 2000747 (`test-2000747`), a held-out generated test track, 1,461 m long with no jumps and up to 11° of banking; this model never saw it during training.
- **Evaluation:** official evaluation in `results/generalist/seed0/eval_test.csv` (standing start, most probable action, final checkpoint): finished in 43.35 s; the scripted driver needs 79.77 s, so this is 1.84× its speed. The clip replays this run.
- **Why this clip:** chosen by a fixed rule as the highest-scoring finished track of the 779 test tracks it finished in its official evaluation.

#### 4. Scripted driver on the same held-out track, for comparison

[![Scripted driver on the same held-out track, for comparison: scripted-driver on test-2000747](docs/videos/scripted-driver_test-2000747.gif)](docs/videos/scripted-driver_test-2000747.mp4)

- **What you see:** The same track as the clip before, driven by the hand-written scripted driver. It drives the track cleanly, but it is cautious: in the bends it drives at about half the generalist's speed, about a third in the tightest ones, and it never reaches the speeds the generalist holds on the straights, so it needs almost twice as long (speeds measured from both recorded runs). Its time on each track is the yardstick of the score: 1.0 means as fast as this driver.
- **Model:** `baselines/scripted/seed0`: the scripted driver, a hand-written controller (pure-pursuit steering and a curvature-based speed profile, see [The scripted driver](#the-scripted-driver)) with its 2 parameters tuned on validation tracks before any training (a_lat = 6.0 m/s², look-ahead gain = 0.3 s); nothing is learned, and its time on each track is the reference that scores 1.0.
- **Map:** Unseen test track 2000747 (`test-2000747`), a held-out generated test track, 1,461 m long with no jumps and up to 11° of banking; the scripted driver is not trained; it drove this track before at three speed settings to certify it, and its run at the normal setting set the reference time.
- **Evaluation:** official evaluation in `results/baselines/scripted/seed0/eval_test.csv` (standing start, deterministic controller): finished in 79.75 s (the track's reference time, from the scripted driver's separate certification run, is 79.77 s). The clip replays this run.
- **Why this clip:** chosen by a fixed rule as the same track as the generalist/seed0 clip: the highest-scoring finished track of the 779 test tracks `generalist/seed0` finished in its official evaluation.

#### 5. Typical generalist lap on a held-out generated track it never saw in training

[![Typical generalist lap on a held-out generated track it never saw in training: generalist-seed0 on test-2000386](docs/videos/generalist-seed0_test-2000386.gif)](docs/videos/generalist-seed0_test-2000386.mp4)

- **What you see:** Not the best lap but a typical one: the median of the generalist's finished test tracks that have a jump. It shows what most of its successful laps on unseen tracks look like: a clean run with a jump, clearly faster than the scripted driver but less spectacular than the best lap.
- **Model:** `generalist/seed0`: PPO, trained by reinforcement learning for 1 billion agent steps on 48,949 generated training tracks (seed 0, 1.3 h on one GPU).
- **Map:** Unseen test track 2000386 (`test-2000386`), a held-out generated test track, 1,097 m long with 1 jump and up to 10° of banking; this model never saw it during training.
- **Evaluation:** official evaluation in `results/generalist/seed0/eval_test.csv` (standing start, most probable action, final checkpoint): finished in 33.01 s; the scripted driver needs 49.36 s, so this is 1.50× its speed. The clip replays this run.
- **Why this clip:** chosen by a fixed rule as the median-scoring finished track among those with at least one jump (397 test tracks with a jump that it finished) in its official evaluation.

#### 6. Seed 1's specialist finishes a held-out track it never trained on: it generalized

[![Seed 1's specialist finishes a held-out track it never trained on: it generalized: specialist-campaign-01-seed1 on test-2000510](docs/videos/specialist-campaign-01-seed1_test-2000510.gif)](docs/videos/specialist-campaign-01-seed1_test-2000510.mp4)

- **What you see:** This is generalization too, by a specialist: driving well on a track it never saw in training. It is a second specialist, trained the same way on campaign track 1 only but with seed 1. It finishes about one unseen test track in five, and this is a typical one of them (median score). Its finishes lean towards easier tracks like this one: shorter, less banked and with fewer jumps than average. Where its driving carries over it is fast: on the tracks both finish it is as fast as the generalist, slightly faster on most of them, and on this track the two times are almost equal (see the evaluation line). But the generalist also finishes almost all of the tracks the specialist finishes, plus many harder ones the specialist falls off: about four unseen test tracks in five. That is the difference between learning one track and learning many.
- **Model:** `specialist-campaign-01/seed1`: PPO, trained by reinforcement learning for 200 million agent steps on campaign-01 only (seed 1, 0.2 h on one GPU).
- **Map:** Unseen test track 2000510 (`test-2000510`), a held-out generated test track, 934 m long with no jumps and up to 3° of banking; this model never saw it during training.
- **Evaluation:** official evaluation in `results/specialist-campaign-01/seed1/eval_test.csv` (standing start, most probable action, final checkpoint): finished in 27.63 s; the scripted driver needs 40.29 s, so this is 1.46× its speed; on the same track `generalist/seed0` finished in 27.61 s. The clip replays this run.
- **Why this clip:** chosen by a fixed rule as the median-scoring finished track of the 192 test tracks it finished in its official evaluation.

### Negative results

#### 7. The specialist does not generalize: clip 1's model on clip 2's track, which it never trained on

[![The specialist does not generalize: clip 1's model on clip 2's track, which it never trained on: specialist-campaign-01-seed0 on campaign-04](docs/videos/specialist-campaign-01-seed0_campaign-04.gif)](docs/videos/specialist-campaign-01-seed0_campaign-04.mp4)

- **What you see:** The specialist from clip 1, on the track of clip 2, which it never trained on. For the first seconds it accelerates exactly like the generalist, but then it brakes to a crawl, drifts towards the edge of a bend and drops off the road, while the generalist on the same track keeps accelerating (clip 2; speeds compared from both recorded runs). Trained on one track, it learned to drive that track, and that driving does not carry over to a different layout, which is why the README's results show it finishing so few unseen tracks.
- **Model:** `specialist-campaign-01/seed0`: PPO, trained by reinforcement learning for 200 million agent steps on campaign-01 only (seed 0, 0.3 h on one GPU).
- **Map:** Technical (`campaign-04`), a hand-made campaign track, 666 m long with no jumps and up to 5° of banking; this model never saw it during training.
- **Evaluation:** official evaluation in `results/specialist-campaign-01/seed0/eval_campaign.csv` (standing start, most probable action, final checkpoint): did not finish: fell after 7.44 s at the 73 m mark of the road, whose start line is at about 6 m; the scripted driver finishes in 42.52 s. The clip replays this run.
- **Why this clip:** chosen by a fixed rule as the same track as the generalist/seed0 clip: the highest-scoring finished track of the 5 campaign tracks `generalist/seed0` finished in its official evaluation.

#### 8. Generalization failure on a held-out track: the generalist falls off halfway round

[![Generalization failure on a held-out track: the generalist falls off halfway round: generalist-seed0 on test-2000430](docs/videos/generalist-seed0_test-2000430.gif)](docs/videos/generalist-seed0_test-2000430.mp4)

- **What you see:** Generalization does not always work. About one unseen track in five ends like this: the generalist enters a bend too fast, cannot hold the line and leaves the road on the outside. Most of its falls come right after tight corners rather than at jumps (failure analysis in `results/generalist/seed*/failures_*.json`): it trades safety for speed.
- **Model:** `generalist/seed0`: PPO, trained by reinforcement learning for 1 billion agent steps on 48,949 generated training tracks (seed 0, 1.3 h on one GPU).
- **Map:** Unseen test track 2000430 (`test-2000430`), a held-out generated test track, 1,559 m long with no jumps and up to 14° of banking; this model never saw it during training.
- **Evaluation:** official evaluation in `results/generalist/seed0/eval_test.csv` (standing start, most probable action, final checkpoint): did not finish: fell after 24.43 s at the 776 m mark of the road, whose start line is at about 6 m; the scripted driver finishes in 66.30 s. The clip replays this run.
- **Why this clip:** chosen by a fixed rule as the fall whose position is closest to the middle of its track among its 190 falls on test tracks in its official evaluation.

#### 9. Generalization failure beyond the training range: a corner tighter than any training track

[![Generalization failure beyond the training range: a corner tighter than any training track: generalist-seed0 on oor-3000123](docs/videos/generalist-seed0_oor-3000123.gif)](docs/videos/generalist-seed0_oor-3000123.mp4)

- **What you see:** This track was generated with tighter corners than any track the generalist trained on. It approaches the corner at a speed that would suit the wider corners it knows and flies off the outside. Learning from many tracks lets it drive new combinations of familiar features, but not features outside what it has seen: on tracks like this it almost always falls, while longer jumps than in training, for example, are handled well (see the results).
- **Model:** `generalist/seed0`: PPO, trained by reinforcement learning for 1 billion agent steps on 48,949 generated training tracks (seed 0, 1.3 h on one GPU).
- **Map:** Out-of-range track 3000123 (`oor-3000123`), a held-out out-of-range test track with one factor beyond the training range, arc radius 14–22 m (training: 22–120 m), 855 m long with 2 jumps and up to 9° of banking; this model never saw it during training.
- **Evaluation:** official evaluation in `results/generalist/seed0/eval_oor.csv` (standing start, most probable action, final checkpoint): did not finish: fell after 17.76 s at the 449 m mark of the road, whose start line is at about 6 m; the scripted driver finishes in 52.16 s. The clip replays this run.
- **Why this clip:** chosen by a fixed rule as the fall whose position is closest to the middle of its track among its 43 falls on tight-turn out-of-range tracks in its official evaluation.

### Controls

#### 10. Untrained network (control) on the specialist's track

[![Untrained network (control) on the specialist's track: untrained-seed0 on campaign-01](docs/videos/untrained-seed0_campaign-01.gif)](docs/videos/untrained-seed0_campaign-01.mp4)

- **What you see:** Like every evaluated network, it takes its most probable action at each step instead of sampling one. With random initial weights its output layer starts close to zero (orthogonal initialisation with gain 0.01, the CleanRL convention), so it picks almost the same keys every step, here steering right while coasting, and never presses gas. Sampled instead of taken greedily, the same network would press keys almost uniformly at random, which is how PPO starts exploring.
- **Model:** `baselines/untrained/seed0`: the same network as the trained agents (2 × 256 units) with random initial weights (seed 0) and no training; a control.
- **Map:** First Flight (`campaign-01`), a hand-made campaign track, 628 m long with 1 jump and up to 6° of banking; this network was never trained on any track.
- **Evaluation:** official evaluation in `results/baselines/untrained/seed0/eval_campaign.csv` (standing start, most probable action, untrained weights): did not finish: stalled after 2.00 s at the 6 m mark of the road, whose start line is at about 6 m; the scripted driver finishes in 30.17 s. The clip replays this run.

#### 11. Untrained network with sampled actions: almost uniformly random keys, as PPO starts exploring

[![Untrained network with sampled actions: almost uniformly random keys, as PPO starts exploring: untrained-seed0-sampled on campaign-01](docs/videos/untrained-seed0-sampled_campaign-01.gif)](docs/videos/untrained-seed0-sampled_campaign-01.mp4)

- **What you see:** The same network and weights as the clip before. The official evaluation takes the most probable action; here the keys of every step are drawn from the network's own probabilities, which are close to one in three for each steering and each pedal choice, so they are almost uniformly random, as at the start of PPO training. The car jitters between gas, coast and brake and drifts a few dozen metres before it is out for lack of progress. This is a demonstration run, not part of the scored evaluation.
- **Model:** `demos/untrained-sampled/seed0`: the untrained control network (random initial weights, seed 0) with each action sampled from its probabilities (sampling seed 1000) instead of the most probable one.
- **Map:** First Flight (`campaign-01`), a hand-made campaign track, 628 m long with 1 jump and up to 6° of banking; this network was never trained on any track.
- **Evaluation:** demonstration run through the same evaluator, recorded in `results/demos/untrained-sampled/seed0/eval_campaign.csv` (standing start, sampled actions; not scored): did not finish: stalled after 28.99 s at the 52 m mark of the road, whose start line is at about 6 m; the scripted driver finishes in 30.17 s. The clip replays this run.
- **Over many runs:** in 200 runs each on this track, random actions are out after 9.4 s on average (median 6.1 s, 10–90 % range 2.0–21.0 s) and the untrained network with sampled actions after 9.8 s (median 6.5 s, 2.0–23.1 s), with no detectable difference between them (Mann–Whitney p = 0.50 for the time, 0.48 for the progress). The gap between the two random clips is therefore consistent with luck, and this run is a lucky one, above the 90th percentile of its runs (`results/demos/random-vs-sampled/campaign-01.json`, `scripts/14_random_vs_sampled.py`).

#### 12. Random actions (control) on the specialist's track

[![Random actions (control) on the specialist's track: random-seed0 on campaign-01](docs/videos/random-seed0_campaign-01.gif)](docs/videos/random-seed0_campaign-01.mp4)

- **What you see:** This control presses a uniformly random key combination every agent step (0.05 s). Gas, coast and brake, which reverses at a standstill, each come up a third of the time and cancel out, so the car makes almost no progress and is out under the "no 0.5 m of progress in 2 s" rule.
- **Model:** `baselines/random/seed0`: random actions, a uniformly random key combination every agent step from a seeded generator (seed 0); no network and no training; a control.
- **Map:** First Flight (`campaign-01`), a hand-made campaign track, 628 m long with 1 jump and up to 6° of banking; random actions ignore the track entirely.
- **Evaluation:** official evaluation in `results/baselines/random/seed0/eval_campaign.csv` (standing start, seeded random keys): did not finish: stalled after 2.00 s at the 6 m mark of the road, whose start line is at about 6 m; the scripted driver finishes in 30.17 s. The clip replays this run.
- **Over many runs:** in 200 runs each on this track, random actions are out after 9.4 s on average (median 6.1 s, 10–90 % range 2.0–21.0 s) and the untrained network with sampled actions after 9.8 s (median 6.5 s, 2.0–23.1 s), with no detectable difference between them (Mann–Whitney p = 0.50 for the time, 0.48 for the progress). The gap between the two random clips is therefore consistent with luck, and this run is an unlucky one: 27% of its runs end at 2.0 s like this one (`results/demos/random-vs-sampled/campaign-01.json`, `scripts/14_random_vs_sampled.py`).
<!-- VIDEOS:END -->

## Results

<!-- RESULTS:START -->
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

<!-- RESULTS:END -->

### Findings in more detail

The generated text above gives the numbers. These hand-written notes add what the numbers alone do not say.

- Hypotheses, read preliminarily from one seed per configuration (not the preregistered tests): H1 (beats the scripted driver on unseen tracks), H2 (track diversity is what generalises) and H3 (uses the look-ahead) all point the predicted way, with intervals clear of their thresholds. These intervals reflect only which test tracks were sampled, not seed-to-seed variation. H3 compares with a blind agent trained without the look-ahead, so it shows that the look-ahead helps the recipe, not how the trained generalist uses it; H2 compares only the two ends of the training-set-size range (1 track and the whole pool). Seed sensitivity, hyperparameter sensitivity, imitation and hybrids, and the rest of phase 2 are not done. Numbers: [Results](#results).
- The generalist's failures are falls off the road, mostly right after tight corners, not at jumps ([`scripts/09_failure_analysis.py`](scripts/09_failure_analysis.py), `results/generalist/seed*/failures_*.json`; validation and training-sample tracks, a correlation, not a causal test). The out-of-range pattern in the highlights (it falls on most tracks with tighter turns than any in training, while longer jumps than in training transfer well) holds for both generalist seeds (per-track results in `results/generalist/seed*/eval_oor.csv`, variants in `results/tracks/oor_features.csv`).
- No exploit of a physics quirk has been found so far. Every exploit flag so far came from a run that did not finish (counts per run in [`reports/summary.md`](reports/summary.md#evaluator-flags)); the flags of the first generalist were replayed step by step and fit a cannon-es suspension quirk that adds a little energy when a wheel touches a surface at a steep angle ([`docs/physics.md`](docs/physics.md)), while the later flags have not been replayed one by one. One earlier false alarm led to a better energy detector that also counts rotation. The two detectors check speed and energy gained while coasting, not cornering grip; the car's configured grip allows about 4.5 g of cornering on flat ground ([`docs/physics.md`](docs/physics.md#grip-limit)).
- A CEM planner (model-predictive control in the simulator) finishes nearly every track it was run on, but the trained generalist is faster wherever both finish, so CEM is reported as a planning reference, not as an upper bound.
- Measurement lessons, each recorded as a dated amendment: official evaluations now compile the simulator afresh for each set (float32 rounding had made scores depend on evaluation order), and a few percent of tracks are decided by such rounding noise. Details: [`reports/notes/first-models.md`](reports/notes/first-models.md).

### Status

**Status (2026-11-14): training is paused; the remaining runs are postponed to a later date.** Phase 1 is done: both first models (a specialist on one track and a generalist on the generated training pool) learned with the preregistered starting recipe and passed their learning gates, so the recipe was frozen unchanged. Phase 2 (one seed of every experiment) is partly done: the generalist, blind control, PQN, the five specialists, the five specialists fine-tuned from the generalist and the single-track ablation are evaluated; the other training-set sizes and the input, action and reward ablations are not. Phase 3 has no runs, because no agent used a physics exploit. Phases 4 (imitation and hybrids), 5 (hyperparameter sensitivity) and 6 (seed sensitivity, where H1-H3 are formally tested) have not started. The [results](#results) section and the chart below are generated from the result files; every trained configuration has one seed so far (the generalist also has its pilot, seed 0), so every number is preliminary. How to resume: [Reproduce](#reproduce).

![Run matrix status by phase: runs evaluated and postponed](reports/figures/diagram_run_status.png)

## In plain words and for experts

**In plain words.** RacingMania is a small car racing game that runs in a web browser. A computer program learns to drive in it by trial and error. At first it presses keys almost at random. Every metre it drives along the road earns it a little reward, and after about a billion decisions it has learned which keys bring it round a track fast without falling off. It practises on tens of thousands of randomly built tracks and is then tested on tracks it has never seen, the way a driver who learned on many roads should cope with a new one. Its yardstick is a careful driving program written by hand: a score of 1.0 means as fast as that program. The trained driver finishes most new tracks, and where it finishes it is clearly faster than the hand-written driver. It falls off corners that are tighter than any it practised on, and drivers trained on a single track mostly fail on other tracks.

**For experts.** The game runs the car physics of [cannon-es](https://github.com/pmndrs/cannon-es) (`RaycastVehicle`, whose code follows Bullet's `btRaycastVehicle`) unchanged in the browser. For training, the same per-tick computation is ported line by line to batched PyTorch, so thousands of cars, spread over thousands of tracks (16,384 cars on 4,096 loaded tracks), run in parallel on one GPU. Tests run the original code in Node.js and require the port to match it to 1e-9 in 64-bit floats; the largest difference measured after one tick from 6,000 random states is 7e-15 ([`results/parity.json`](results/parity.json)). A seeded generator builds tracks from straights, arcs, hills, banking and jumps; a track is kept only if a scripted pure-pursuit driver can finish it, and that driver's time is the reference for the score. The agent sees its own motion and the next 114 m of road in its own frame, presses the same keys a player has (left/none/right × gas/coast/brake, 20 times a second), and is rewarded only for metres of progress along the road. Its policy is a small neural network (two hidden layers of 256 tanh units) trained with PPO; the network, reward and training settings are spelled out in [Agent](#agent-network-architecture-reward-and-ppo-settings).

In the field's terms: model-free, on-policy RL (PPO with the clipped surrogate objective ([Schulman et al. 2017](https://arxiv.org/abs/1707.06347)) and generalized advantage estimation ([Schulman et al. 2016](https://arxiv.org/abs/1506.02438)), separate actor and critic MLPs) with a factored multi-discrete action space (two 3-way categorical heads). The observation is privileged and egocentric: track geometry from the game, not pixels. The main test is zero-shot generalisation to held-out seeds of a procedural generator, close to protocol C of [Kirk et al. 2023](https://arxiv.org/abs/2111.09794), which they note tests generalisation only in a weak sense. Out-of-range tracks (one generator factor beyond training) test extrapolation, and five hand-made tracks test transfer to tracks not built by the generator. The training-set-size ablation follows [Cobbe et al. 2019](https://arxiv.org/abs/1812.02341) and [2020](https://arxiv.org/abs/1912.01588). The metric adapts SPL ([Anderson et al. 2018](https://arxiv.org/abs/1807.06757)) from path length to time. Intervals are two-level (seeds × tracks) bootstraps, and the confirmatory tests are one-sided t-tests with the Holm correction ([Holm 1979](https://www.jstor.org/stable/4615733)), preregistered ([preregistration](reports/preregistration.md)), with IQM and probability of improvement as cross-checks ([Agarwal et al. 2021](https://arxiv.org/abs/2108.13264)).

## What is new here

Prior work trained agents for TrackMania against the real game, sped up through TMInterface ([Linesight](https://github.com/Linesight-RL/linesight)) or in real time ([TMRL](https://github.com/trackmania-rl/tmrl)), or for Gran Turismo on PlayStations ([Fuchs et al. 2021](https://arxiv.org/abs/2008.07971), [GT Sophy](https://doi.org/10.1038/s41586-021-04357-7)), on one or a handful of tracks. Evidence that one policy drives unseen tracks is thin for cars; the closest studies are for drones ([Song et al. 2021](https://arxiv.org/abs/2103.08624): 97.4 % success on 1,000 randomly generated tracks; [Green et al. 2026](https://arxiv.org/abs/2606.27348), a preprint: 69.8 % on 40 unseen tracks). This project combines, as far as our searches found for the first time: a playable game and a training simulator that share one tested physics implementation; a 3D car with suspension, hills, banking and jumps on keyboard-style actions; a preregistered design for testing on 1,000 held-out test seeds (scored on the tracks the scripted driver certifies) with ten training seeds, a scripted driver, a blind control and a training-set-size ablation (one training seed per configuration has run so far, so the preregistered tests are not done); and systematic reporting of physics exploits the agents find instead of removing them. Details and limits of this claim are in the [literature review, section 14](reports/literature-review.md#14-gaps-and-what-is-new-here).

## Method

### The game and its physics

- **Car.** A chassis box (500 kg, 4.7 × 1.1 × 2.0 m) on four spring-damper suspension rays; tyre forces are cannon-es's side-friction and rolling-friction impulses limited by a friction ellipse (sideways grip up to `side_acceleration` × `friction_slip` = 3 × 1.5 times the wheel load, about 4.5 g on flat ground). The engine force fades to zero at the top speed (45 m/s), braking is an impulse per tick, and steering is rate-limited and loses authority with speed. All numbers live in [`web/assets/vehicle.json`](web/assets/vehicle.json), read by both the game and the port.
- **Tick.** 100 physics ticks per second; one action is held for 5 ticks. One tick is gravity → velocity damping → `RaycastVehicle.updateVehicle` → semi-implicit Euler integration, exactly as in cannon-es ([`docs/physics.md`](docs/physics.md)).
- **Rules.** Checkpoints in order; a run is *out* when the car falls 3 m below the road, stays airborne for 5 s, or makes no 0.5 m of progress in 2 s. Players respawn at the last checkpoint with the clock running; for the agent an out ends the episode.
- **Known quirks** of cannon-es (braking not limited by grip on a wheel whose side impulse is exactly zero, no rolling resistance under throttle (the game adds a small brake impulse when coasting), one ray per wheel, and a wheel touching a surface at a steep angle pushing up to 10× harder without damping) are left in on purpose and reported if agents exploit them ([`docs/physics.md`](docs/physics.md)), the way TrackMania players use "uberbugs" ([TAS Exchange FAQ](https://tmtas.exchange/faq)) and OpenAI's hide-and-seek agents learned box surfing ([Baker et al. 2020](https://arxiv.org/abs/1909.07528)).

### Tracks

A track is a ribbon in the sense of [Perantoni & Limebeer 2015](https://doi.org/10.1115/1.4028253): a centreline sampled every 2 m, a banked left vector per sample, a 12 m wide road, gaps for jumps and checkpoints. Plans follow the [TORCS track format](https://torcs.sourceforge.net/api/track_manual.html): straights and arcs with height changes and banking, plus parabolic-kicker jumps on long straights. Generated tracks are identified by seeds in disjoint ranges:

| Set | Seeds | Use |
|---|---|---|
| Training pool | 0–49,999 | training only |
| Validation | 1,000,000–1,000,199 | every development decision |
| Test | 2,000,000–2,000,999 | reported scores only; each read is logged |
| Out-of-range test | 3,000,000–3,000,199 | one factor beyond the training range |
| Unfiltered test | 2,000,000–2,000,199, without certification | secondary check that the certification filter does not flatter the score; the scripted driver finished every one of these tracks at its normal speed (the ones certification removed failed only at 0.9× or 1.1×), so this set does not contain tracks the scripted driver cannot drive at all |
| Campaign | 5 hand-made | the game, the specialist experiment, and a hand-made set no generalist trains on |

A candidate track enters a set only if the scripted driver finishes it at 0.9, 1.0 and 1.1 × its target speeds; the time at 1.0 is the track's reference time.

![Track sets and evaluation protocol: seed ranges, generated and certified track counts, what each set is used for, and the primary metric](reports/figures/diagram_protocol.png)

### Agent: network architecture, reward and PPO settings

The learning algorithm is PPO ([Schulman et al. 2017](https://arxiv.org/abs/1707.06347)), adapted from CleanRL's GPU script ([CleanRL](https://github.com/vwxyzjn/cleanrl), [Huang et al. 2022](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)). Code: [`src/racingmania/rl/networks.py`](src/racingmania/rl/networks.py), [`src/racingmania/rl/ppo.py`](src/racingmania/rl/ppo.py), [`src/racingmania/env/obs.py`](src/racingmania/env/obs.py), [`src/racingmania/env/vec_env.py`](src/racingmania/env/vec_env.py).

**Deep-learning architecture.** An actor-critic made of two separate multilayer perceptrons with no shared layers:

- **Actor (policy):** 160 inputs → 256 tanh units → 256 tanh units → 6 outputs, read as two 3-way categorical distributions: steering (left, none, right) and pedal (gas, coast, brake). The action is the pair, one of the nine keyboard combinations; their log-probabilities and entropies are summed, as in the multi-discrete PPO of Huang et al. ([`ppo_multidiscrete.py`](https://github.com/vwxyzjn/ppo-implementation-details/blob/main/ppo_multidiscrete.py)).
- **Critic (value function):** 160 inputs → 256 tanh units → 256 tanh units → 1 output, the expected discounted return.
- **Size and initialisation:** 108,550 + 107,265 = 215,815 parameters. Weights are orthogonal with gain √2 in the hidden layers, 0.01 in the actor's output layer (so the untrained policy starts close to uniform) and 1.0 in the critic's output layer (CleanRL's `layer_init`).
- **Input normalisation:** a running mean and variance of the observations, updated during training and clipped to ±10 standard deviations, frozen for evaluation and export. The browser game runs one ONNX graph that contains the observation code, this normaliser and the actor.

The network diagram (observation, normaliser, actor and critic, parameter counts) is in [Architecture](#architecture).

**Observation (160 numbers, all in the car's own frame):** velocity (3) and spin (3); the direction of gravity (3), which gives pitch and roll; steering angle (1); which wheels touch the road (4); the previous action, one-hot (6); and the next 20 centreline points, one every 6 m, so 114 m of road ahead (60), the road's left direction at each of them, which encodes heading and banking (60), and whether each is a gap to jump (20).

**Reward and episode details:**

- **Reward per agent step:** 0.1 × the metres of progress made along the road during that step. Progress is the car's position projected onto the track centreline, measured as 3D distance along the road, so driving backwards gives a negative reward. Faster driving earns the same total reward sooner, which the discount turns into a higher return.
- **Nothing else in the reward:** no time penalty, no crash penalty, no finish bonus, and no terms from the scripted driver. A per-step time cost (0.06) and a fall penalty (5.0) are tested only as ablations.
- **How a crash costs reward:** falling more than 3 m below the road, being airborne for 5 s, or making less than 0.5 m of progress in 2 s ends the episode as terminal (value 0). The agent loses all the progress it would have made after that point.
- **Finishing:** the episode also ends as terminal, after the last step's progress is counted.
- **Starts:** half of the episodes start at the official start line; the other half start at a random point on the centreline, heading along the road, at 0–30 m/s with up to half the half-width of sideways offset. Starts spread along the course follow [Song et al. 2021](https://arxiv.org/abs/2103.08624) (drones, hover starts along the track); moving starts follow [Fuchs et al. 2021](https://arxiv.org/abs/2008.07971) (100 km/h starts); the 0–30 m/s range is this project's own choice.
- **Time limit:** 1,500 agent steps (75 s). A truncated episode is bootstrapped by adding γ·V(final observation) to its last reward: the idea of bootstrapping time-outs with the critic is from [Rudin et al. 2021](https://arxiv.org/abs/2109.11978), whose code adds γ·V of the state before the last step; using the final observation follows Gymnasium's [termination/truncation](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) rule. Episodes cut off when a generalist's tracks are swapped (every 20 iterations) end at a rollout boundary, where the value of the next state continues the return as usual.

**PPO settings (the frozen recipe):**

- **Batch:** 16,384 cars in parallel × 32 steps = 524,288 agent steps per update, in 5 epochs of 4 minibatches.
- **Returns and advantages:** discount γ = 0.99 (about a 5-second horizon at 20 decisions per second) and GAE λ = 0.95. Advantages are normalised per minibatch; there is no reward normalisation.
- **Loss:** clipped surrogate objective with clip 0.2; value loss 0.5 × squared error, weight 1.0, not clipped; entropy bonus 0.01.
- **Optimiser:** Adam (eps 1e-5) with gradient-norm clipping at 1.0. The learning rate starts at 1e-3 and is adapted after every minibatch towards a KL divergence of 0.01: divided by 1.5 above 0.02, multiplied by 1.5 below 0.005, kept within 1e-5 and 1e-2 (Rudin et al. 2021).
- **Budget:** a generalist trains for 1 billion agent steps, with 4,096 tracks on the GPU at a time, swapped for a new random set every 20 iterations; a specialist trains for 200 million steps on its one track.
- **Changes from CleanRL's GPU script** ([`ppo_continuous_action_isaacgym.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action_isaacgym/ppo_continuous_action_isaacgym.py)): categorical action heads (the script has continuous actions only), the entropy bonus (its default is 0), the KL-adaptive learning rate and time-limit bootstrapping (both after Rudin et al. 2021; the script treats a time-out like a termination), observation normalisation with clipping ([Huang et al. 2022](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)), and different batch and loss settings (the script uses 4,096 × 16 steps, 2 minibatches, 4 epochs, learning rate 0.0026 and value weight 2).

### The scripted driver

The scripted driver ([`src/racingmania/drivers/scripted.py`](src/racingmania/drivers/scripted.py)) is a classical controller written by hand. It is not learned, it trains nothing, and the RL agents never see its actions, states or times. Every agent step (20 times a second), on the same three-way keys as a player, it does three things:

1. **Steers by pure pursuit** ([Coulter 1992](https://publications.ri.cmu.edu/storage/publications/pub_files/pub3/coulter_r_craig_1992_1/coulter_r_craig_1992_1.pdf)). It aims at a point on the centreline a look-ahead distance ahead (0.3 s × its current speed, kept between 8 and 40 m), computes the curvature of the arc through the car and that point (κ = 2y/d², with y the point's sideways offset in the car's frame and d its distance), turns it into a front-wheel angle (atan(wheelbase × κ)), and presses left, nothing or right, whichever brings its rate-limited steering closest to that angle.
2. **Follows a speed profile** planned once per track, in the style of racing-line tools such as [TUM's trajectory_planning_helpers](https://github.com/TUMFTM/trajectory_planning_helpers). The target speed at each 2 m sample is the fastest cornering speed √(a_lat / κ) with a_lat = 6 m/s², capped at the car's top speed of 45 m/s and at 25 m/s from 30 m before a jump to its end. A backward pass then limits braking to 8 m/s², so it slows down early enough before corners.
3. **Works the pedal**: gas below the target speed, brake when more than 1.5 m/s above it, coast in between.

Only two parameters were tuned, on the validation tracks and before any training: a_lat and the look-ahead gain ([`results/tracks/scripted_tuning.json`](results/tracks/scripted_tuning.json)). The tuning rule puts reliability first: the highest share of validation tracks finished at all three certification speeds (0.9, 1.0 and 1.1 × the profile), then, among settings within one percentage point of that share, the lowest mean time ([`src/racingmania/tracks/validate.py`](src/racingmania/tracks/validate.py), `tune_scripted`). The chosen a_lat = 6 m/s² is the lowest value of the grid, because faster settings finished fewer tracks at all three speeds. It is therefore a cautious driver, which is why the trained agents are much faster than it. Its time on a track is that track's reference time, so it scores about 1.0 by construction: in its official evaluation, run in different GPU batches than certification, float32 rounding made it fall on 2 of the 971 certified test tracks and 1 of the 1,000 training-sample tracks (`results/baselines/scripted/seed0/eval_*.csv`). A generated track is kept only if it finishes at all three speeds.

### Evaluation

The primary metric is the **success-weighted speed** (SWS) on the certified tracks of the 1,000 test seeds: per track, (reference time ÷ agent time) if the agent finishes within 3 × the reference time, else 0, averaged over tracks. It adapts SPL ([Anderson et al. 2018](https://arxiv.org/abs/1807.06757)) from path length to time. Every run is scored once, from the standing start with its most probable action, at the final checkpoint (never the best one): generalist-type runs on validation, their own training tracks, campaign, test, out-of-range and unfiltered test tracks; specialists on the campaign and test tracks ([run matrix](configs/run_matrix.yaml)). Baselines: random actions, an untrained network, the scripted driver (about 1.0 by construction) and a CEM planner as a planning reference (its 4.5 s horizon was chosen on validation tracks; it is not a near-optimal bound). Controls: a blind agent without the look-ahead and agents trained on 1–10,000 tracks. The evaluator also flags possible physics exploits (speed above 1.2 × top speed, energy gained while coasting), and each flag is checked by replaying the run ([`scripts/10_diagnose_flag.py`](scripts/10_diagnose_flag.py)). Hypotheses and tests are in the [preregistration](reports/preregistration.md); later changes are dated amendments there and in the [plan](reports/plan.md).

## Code architecture and data flow

```mermaid
flowchart LR
  subgraph Browser["Browser game (web/)"]
    UI["three.js renderer, HUD, menus"] --> SIMJS["web/js/core: RaceSim"]
    SIMJS --> CANNON["cannon-es RaycastVehicle (vendored, unchanged)"]
    POL["onnxruntime-web: policy.onnx"] --> SIMJS
  end
  subgraph Python["Training (src/racingmania/)"]
    GEN["tracks/: generator + certification"] --> POOL["track pools"]
    POOL --> ENV["env/: batched environment"]
    PORT["sim/: PyTorch port of the car physics"] --> ENV
    ENV --> PPO["rl/: PPO, PQN, imitation"]
    PPO --> EVAL["eval/: one evaluator for all drivers"]
    DRV["drivers/: scripted, CEM, random"] --> EVAL
    EVAL --> REP["report/: tables, figures, posters, paper, site data"]
  end
  CANNON <-. "parity tests (Node.js harness)" .-> PORT
  PPO -- "export/: ONNX" --> POL
  EVAL -- "ghost replays" --> UI
```

### What happens when you run the pipeline

1. `01_generate_tracks.py` tunes the scripted driver on validation candidates, generates every set in parallel, drives each candidate to certify it, and saves the sets as pools (large files under `RACINGMANIA_DATA_DIR`) with summaries in `results/tracks/`.
2. `02_train.py` trains one run on the GPU, logging to the terminal, a timestamped log file, `results/<run>/train_metrics.csv` and TensorBoard, evaluating on validation tracks every 10 minutes and checkpointing every 10 minutes (it resumes automatically after a crash or reboot).
3. `03_evaluate.py` scores the final checkpoint on the chosen sets with the common evaluator and writes per-track CSVs; reading the test sets is logged.
4. `04_baselines.py` scores the training-free baselines the same way.
5. `06_export_web.py` exports the policy to ONNX (checked against PyTorch), copies the AI's runs as ghosts, and registers both in the game.
6. `07_make_report.py` regenerates every table, figure, report, the paper, this README's highlights, results and to-do blocks and the results website from the result files.
7. `05_run_matrix.py` runs steps 2, 3 and 5 for every run of the [run matrix](configs/run_matrix.yaml) and rebuilds the report (step 6) in its publish step (track generation and the baselines are run once by hand beforehand), publishing to GitHub and Hugging Face before training, after training and after evaluation (paused since 2026-11-14; see [Reproduce](#reproduce)).
8. Optional, by hand: `13_sampled_untrained_demo.py` (the untrained network with sampled actions, the ghost of clip 11) and `15_io_example.py` (the recorded inputs and outputs behind the input/output figure) write to `results/demos/`. Neither is a scored run.

## Install

Requirements: Windows 11 or Linux, an NVIDIA GPU with a recent driver (training used an RTX 5070 Laptop GPU, 8 GB), [uv](https://docs.astral.sh/uv/), Node.js ≥ 20 (for the parity tests), and optionally WSL2 on Windows (`torch.compile` works there and made the simulator about 10× faster than without it in our measurements; [`reports/plan.md`](reports/plan.md), amendments, and [`reports/notes/first-models.md`](reports/notes/first-models.md)).

```bash
git clone https://github.com/BurnyCoder/reinforcement-learning-in-trackmania-like-racing-game.git
```

```bash
cd reinforcement-learning-in-trackmania-like-racing-game
```

```bash
uv sync
```

```bash
npm install
```

Copy `.env.example` to `.env` and set `RACINGMANIA_DATA_DIR` to a folder with ~20 GB free. PyTorch is installed from the CUDA 13.2 wheel index configured in `pyproject.toml`.

In WSL2, keep the Linux virtual environment on the Linux file system:

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/venvs/racingmania && uv sync
```

## Play

Online: <https://burnycoder.github.io/reinforcement-learning-in-trackmania-like-racing-game/> (deployed from `web/` by `.github/workflows/pages.yml` on every push to `main` that changes `web/`). Locally:

```bash
uv run python -m http.server 8123 --directory web
```

Then open <http://localhost:8123/>. Arrows or WASD drive (up = gas, down = brake/reverse), Enter or R restarts, Backspace respawns at the last checkpoint, Esc returns to the menu. Each run you drive starts with a 1.5 s "3, 2, 1, GO!" countdown (watching an AI or a replay starts at once) during which the clock stays at zero; keys held during the countdown, or held through a restart, act from the first physics tick, so holding gas gives a full-throttle start. Besides the five campaign tracks, the menu has five held-out tracks (four test tracks and one out-of-range track, added by [`scripts/12_export_unseen_track.py`](scripts/12_export_unseen_track.py)) on which you can race the generalist on tracks it never saw. Each track's panel has an AI drivers table: every exported network and every recorded official run on that track (including the scripted driver's and runs that fell off), best time on that track first, with its medal, whether it was trained on that track, and a ghost toggle. The chosen driver is the one "Race vs AI" and "Watch AI" run live in the browser, and whose recorded run "Watch replay" plays.

## Reproduce

```bash
uv run pytest tests/unit tests/parity -q
```

```bash
uv run python scripts/bench_sim.py --compile
```

```bash
uv run python scripts/01_generate_tracks.py
```

```bash
uv run python scripts/04_baselines.py --sets val train_sample campaign test oor test_unfiltered --cem
```

```bash
uv run python scripts/05_run_matrix.py
```

```bash
uv run python scripts/07_make_report.py
```

**Resuming the paused training.** Training was paused on 2026-11-14 (`paused` block in [`configs/run_matrix.yaml`](configs/run_matrix.yaml)); while that block is present the queue does not start, and the report lists the runs without results as postponed. To resume, delete the block and run `uv run python scripts/05_run_matrix.py --phases 2-single-seed 4-imitation-hybrids 5-hyperparameters 6-seed-sensitivity` (Windows; GPU work runs in WSL). The queue skips evaluated runs, resumes interrupted ones from their checkpoints, and publishes before training, after training and after evaluation. Phase 4 first needs its focused literature search and a preregistration amendment fixing the imitation and hybrid variants ([`reports/plan.md`](reports/plan.md)).

Single runs: `uv run python scripts/02_train.py --experiment generalist --seed 1`, then `uv run python scripts/03_evaluate.py --experiment generalist --seed 1 --sets val train_sample train_own campaign test oor test_unfiltered`. Live dashboard during training: `uv run tensorboard --logdir <RACINGMANIA_DATA_DIR>/tensorboard`.

Diagnostics: `scripts/09_failure_analysis.py --run generalist/seed0 --sets val` writes where a run's failures happen (sharpest turn and jumps in the 60 m before each fall, against random places) to `results/<run>/failures_<set>.json`; `scripts/10_diagnose_flag.py --experiment generalist --seed 0 --set train_sample --track train-198` replays an exploit-flagged track step by step with its translational, gravitational and rotational energy; `scripts/tune_cem.py 30 60 90` compares CEM planning horizons on validation tracks.

Videos: `scripts/12_export_unseen_track.py --run generalist/seed0 --split test --rule best median_jump mid_fail --ghosts scripted run` adds the held-out test tracks chosen by fixed rules (best lap, typical lap, fall closest to mid-track) to the game menu, together with the scripted driver's and the generalist's official runs on them as ghosts (each checked tick for tick against its result file); `scripts/06_export_web.py --run baselines/untrained/seed0` exports the untrained control; `scripts/11_record_videos.py` then records every clip of [`docs/videos/clips.yaml`](docs/videos/clips.yaml) with Playwright and ffmpeg (game served on port 8123) and rewrites the video section above (`--captions-only` rewrites only the labels).

Input/output example: `scripts/15_io_example.py` (in WSL, GPU) re-runs the official campaign evaluation of `generalist/seed0` (the generalist pilot: the generalist's recipe with seed 0, and the run shown in the videos) with a recorder that logs, at every step on campaign-04, the road ahead it sees, its key probabilities and the keys the scripted driver would press in the same state. It checks that the run matches the official one tick for tick and writes `results/demos/io-example/`, from which the report draws the input/output figure in [Results](#results).

## To-do

Runs of the preregistered run matrix that are not evaluated yet (generated from the run statuses):

<!-- TODO:START -->
- [ ] One seed of every experiment (phase 2): 14 of 25 runs evaluated; still to run: Trained on 10 tracks, Trained on 100 tracks, Trained on 1,000 tracks, Trained on 10,000 tracks, Ablation: continuous actions, Ablation: 5 look-ahead points, Ablation: 40 look-ahead points, Ablation: time cost, Ablation: 10 Hz actions, Ablation: fall penalty, Ablation: one 9-way head.
- [ ] Imitation and hybrids (phase 4): 0 of 5 runs evaluated; still to run: Behaviour cloning, DAgger, BC then PPO, PPO + reward hints, PPO + scripted start states.
- [ ] Hyperparameter sensitivity (phase 5): 0 of 4 runs evaluated; still to run: HP: learning rate / 3, HP: discount 0.995, HP: 3x512 networks, HP: weight decay 1e-5.
- [ ] Seed sensitivity (phase 6): 0 of 65 runs evaluated; still to run: Generalist (PPO) × 9, Blind control × 4, Trained on 1 track × 4, Specialist (campaign-01) × 4, Specialist (campaign-02) × 4, Specialist (campaign-03) × 4, Specialist (campaign-04) × 4, Specialist (campaign-05) × 4, Trained on 10 tracks × 2, Trained on 100 tracks × 2, Trained on 1,000 tracks × 2, Trained on 10,000 tracks × 2, Ablation: continuous actions × 2, Ablation: 5 look-ahead points × 2, Ablation: 40 look-ahead points × 2, Ablation: time cost × 2, Ablation: 10 Hz actions × 2, Ablation: fall penalty × 2, Ablation: one 9-way head × 2, HP: learning rate / 3, HP: discount 0.995, HP: 3x512 networks, HP: weight decay 1e-5, PQN × 2.

<!-- TODO:END -->

Other work, not runs:

- [ ] Before phase 4: a focused literature search on imitation and hybrid methods, and a preregistration amendment that fixes the imitation and hybrid variants ([`reports/plan.md`](reports/plan.md)).
- [ ] Replay the later exploit flags one by one, as was done for the first generalist's flags ([`scripts/10_diagnose_flag.py`](scripts/10_diagnose_flag.py)).
- [ ] Phase 3 (patched physics) only if an agent is found to use a physics exploit.
- [ ] After each phase: an independent audit, then regenerate the report and publish to GitHub and Hugging Face.
- [ ] After phase 6: run the preregistered tests of H1-H3 (`scripts/07_make_report.py` runs them once all preregistered seeds have test results).

## Features

- Playable browser game: five campaign tracks and five held-out tracks, a 3-2-1 start countdown, medals, splits, your best ghost, an AI drivers table sorted by time (every network and recorded run with its medal and ghost toggle), race against a live AI driver, and replays of the official evaluation runs.
- One physics implementation for game and training, with tick-by-tick parity tests against the original.
- GPU simulator with `torch.compile` in WSL2 (16,384 cars in parallel): a 1-billion-step run took 1.1–1.9 hours of training on an RTX 5070 Laptop GPU (generalist seeds 0 and 1: 1.3 and 1.9 hours; each run's wall time is in `results/<run>/run.json`; `scripts/bench_sim.py` measures the simulator alone).
- Exploit detectors with step-by-step replays, failure-position analysis, and generated videos of the agents' laps.
- Seeded track generator with certification by driving and disjoint train/validation/test seed ranges.
- PPO, PQN, behaviour cloning, DAgger and hybrid variants; scripted, random, untrained and CEM baselines.
- Resumable training, timestamped logs, TensorBoard dashboard, one-command reports, paper-style diagrams (architecture, system, protocol, run status), one-picture summaries (an X/Twitter image and a NeurIPS poster) and paper.
- Hugging Face model cards with videos of each model's official evaluation runs, published automatically with the models.

## Technologies

Python 3.13, PyTorch 2.15 (CUDA 13.2), `torch.compile`/Triton, NumPy, SciPy, Matplotlib, TensorBoard, ONNX and onnxruntime, Hugging Face Hub; JavaScript ES modules, three.js r187, cannon-es 0.20.0, onnxruntime-web 1.31.1; Node.js for the parity harness; Playwright for browser tests; uv; pandoc and typst for the paper.

## Documents and links

| | |
|---|---|
| Play the game | <https://burnycoder.github.io/reinforcement-learning-in-trackmania-like-racing-game/> (or locally, see [Play](#play)) |
| Results explorer | <https://burnycoder.github.io/reinforcement-learning-in-trackmania-like-racing-game/results.html> |
| Models and results on Hugging Face | [RacingMania RL collection](https://huggingface.co/collections/BurnyCoder/racingmania-rl-6af81116a617ddc332308929), [results dataset](https://huggingface.co/datasets/BurnyCoder/racingmania-results); each model card plays videos of that model's official evaluation runs |
| Plan | [`reports/plan.md`](reports/plan.md) |
| Notes for contributors and coding agents | [`AGENTS.md`](AGENTS.md) |
| Preregistration | [`reports/preregistration.md`](reports/preregistration.md) |
| Literature review (fact-checked, 286 claims) | [`reports/literature-review.md`](reports/literature-review.md), [`reports/source-ledger.md`](reports/source-ledger.md) |
| Independent audit of methods, results and citations (2026-11-22) | [`reports/reviews/audit-2026-11-22.md`](reports/reviews/audit-2026-11-22.md) |
| Physics specification | [`docs/physics.md`](docs/physics.md) |
| File formats | [`docs/formats.md`](docs/formats.md) |

## Licence

MIT for this project's code (see `LICENSE`). Third-party code and its licences are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
