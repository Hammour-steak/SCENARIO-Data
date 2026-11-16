# Sweep score

The sweep score measures whether a generated video changes with a physical
parameter as the ground truth does. For each sweep video, it compares the change
of the generated motion relative to the generated base with the change of the
ground-truth motion relative to the ground-truth base. A good response changes
when the ground truth changes and stays put when the ground truth stays put.

A group g holds a base video and K sweep videos that change one parameter of one
target object, and all of them share the first frame, the camera and the seed.
In SCENARIO-Bench every group has a low and a high sweep video, so K = 2.

## Observations

The score uses the 2D center of the visible mask of every moving object. All
videos are compared in a common 720 × 415 view at 12 fps, which gives 49
timestamps over 4 seconds, and the 48 timestamps after the first are scored. For
level k and object o, the support set V(g,k,o) holds the timestamps at which the
object is visible in both the ground-truth base and the ground-truth level-k
video.

## Formula

Both the ground truth and the generated video subtract their own base
trajectory.

$$
d_{g,k,o}(t)=p^{GT}_{g,k,o}(t)-p^{GT}_{g,0,o}(t),\qquad
\hat d_{g,k,o}(t)=\hat p_{g,k,o}(t)-\hat p_{g,0,o}(t).
$$

A per-frame quantity is averaged over the support frames of each object and
level and then over objects and levels.

$$
\mathcal A_g[f]=\frac{1}{K_g O_g}\sum_{k=1}^{K_g}\sum_{o=1}^{O_g}\frac{1}{|V_{g,k,o}|}\sum_{t\in V_{g,k,o}}f_{k,o}(t).
$$

The ground-truth response size s, the response error R and the normalizing
scale D give the score.

$$
s_g=\sqrt{\mathcal A_g[\|d\|^2]},\qquad
R_g=\sqrt{\mathcal A_g[\|\hat d-d\|^2]},\qquad
D_g=\max(s_g,\delta),\qquad
S_g=\max(0,1-R_g/D_g).
$$

δ is one pixel of the common view. When a generated object disappears or can no
longer be recognized at a support frame, the normalized squared error of that
frame is max(1, ‖d‖²/D²). The benchmark score is the mean of the 60 group
scores.

| Case | Score |
| --- | --- |
| The generated response matches the ground truth | S = 1 |
| The ground truth responds clearly and the generated video stays the same as its base | S = 0 |
| The ground truth barely responds and the generated video stays the same as its base | S close to 1 |

## Usage

```bash
python3 benchmark/score_sweep.py \
  --benchmark /path/to/scenario-data/benchmark \
  --observations /path/to/observations \
  --methods scenario das --out /path/to/sweep_scores
```

The benchmark release holds the ground-truth centers in `sweep/gt/<case_id>.npz`.
`observations/<method>/<case_id>.npz` holds the tracked `centers` (49 × objects
× 2) and `visibility` (1 visible, 0 absent) of a method, which the SCENARIO
evaluation code produces with SAM 2. The scorer writes `summary.json` and
`per_group.json` to `--out`.
