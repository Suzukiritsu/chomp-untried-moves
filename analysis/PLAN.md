# Analysis plan (fixed on 2 Dec 2026, before any trained network was scored)

Definitions are those of `PROBLEM.md`. "Search" means the paper's MCTS with root noise off (ε = 0), C = 2.
"Single-winning-move positions" are the 40,147 N-positions with exactly one winning action w.

## 1. The comparison

For each arm (vanilla, AZAL, A0GB) and seed (0, 1, 2), final checkpoint (`model_9`), all 90,638 N-positions:
- **search accuracy**: share of N-positions whose top move after 200 simulations is winning;
- raw-network accuracy: share whose top-prior legal move is winning; share of all 92,377 positions whose value has
  the right sign (positive at N-positions, negative at P-positions).

Success, as set before training: AZAL beats vanilla by at least 0.10 in search accuracy; A0GB recovers at
least a third of that gap, with all three A0GB seeds above all three vanilla seeds.

Per iteration, from the self-play logs: share of stored positions whose value target has the wrong sign (outcome z for
vanilla and AZAL, greedy backup for A0GB; the other target is logged too), separately at N- and P-positions; mean
prior mass on winning moves at N-positions.

## 2. The bound as a predictor (the insight test)

(i) **Identity check.** On every recorded first visit of a winning move (evaluation and self-play),
C·p·√T_w ≥ q_at_T must hold (PROBLEM.md Sec. 5 (a)). Reported as a check of the code, not as a finding.

(ii) **Prediction from the raw network.** For each single-winning-move position s, with priors P (softmax over legal
actions, no noise) and the value table v of the same checkpoint:
- p = P(w);
- q̂ = the largest Q̂(b) over losing moves b with P(b) ≥ p, where Q̂(b) = (1 − v(s_b))/2 for the position s_b that b
  leads to, and Q̂ = 0 for the poisoned square; q̂ = 0 if there is no such b;
- predicted first visit T̂ = max(1, (q̂/(C·p))²).

Prediction: the winning move is visited within t simulations iff T̂ ≤ t. Reported per arm, seed and budget
t ∈ {25, 50, 100, 200, 400, 800, 1600}: actual share visited, predicted share, share of positions where the
prediction is right, and the Spearman correlation between T̂ and T_w over positions where T_w was observed.

(iii) **Where the errors come from**, budget 200, single-winning-move positions: never visited (T_w = −1 or > 200);
visited but valued no higher than the best losing move at the end (q_w_end ≤ q_other_end); visited and valued higher
but not the most visited. Shares per arm.

(iv) **Budget curve.** Share of single-winning-move positions whose top move wins, against t. Secondary prediction:
"found within t" iff T̂ ≤ t/2 and Q̂(w) > q̂ (the winning move is looked at in the first half of the budget and looks
better than the move blocking it).

## 3. Exploratory (reported as such)

Self-play with noise: the chance that a search visits w as a function of the noised root prior of w, against the
same threshold, binned. Per-iteration trajectories of (ii) for vanilla.
