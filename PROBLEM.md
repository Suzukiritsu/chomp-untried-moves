# Problem statement: where AlphaZero's search misses the winning move in 9×10 Chomp

This file fixes the definitions, the source's numbers, the experiment and the claims, so that results can be checked
by code written from this file alone (`verify.py`).

## 1. Source

- B. Kong, T. Ram, T. Y. Yu, *AlphaZero in Sparsely Rewarded Games: Limits and Auxiliary Supervision*,
  arXiv:2607.08984 **v1** (9 July 2026). Cited below as [KRY].
- Their code: https://anonymous.4open.science/r/AlphaZero-Auxiliary-Loss-F74E/ (zip of the whole repository downloaded
  2 Dec 2026, md5 `2ff29a70c4d3fcdffa2948c0807a85fc`). We use `Chomp-Vanilla/src/{chomp.py, mcts.py, resnet.py}`
  unchanged (md5 `78617c61d8cf92fca07593a12e0a3e29`, `5ce9a58a3ff68b577cc1f3641f0636a1`,
  `8b89a8f79b7834623cbe0303428ea6b8`; the site builds the zip on request, so the zip's own checksum changes from one
  download to the next); `Chomp-Auxiliary/src/alphazero.py` defines the auxiliary loss.
  `scripts/get_paper_code.sh` fetches the release and copies those three files to `third_party/paper/`.

## 2. The game

Chomp on a board of H rows and W columns; here **H = 9, W = 10** ([KRY] call it 9×10; Table 6b, App. A.2).
Square (r, c) has row r ∈ {0,…,H−1} and column c ∈ {0,…,W−1}; (0, 0) is the poisoned square.

- **Position.** The set of remaining squares, always of the form {(r, c) : c < s_r} for a row-length profile
  s = (s_0, …, s_{H−1}) with W ≥ s_0 ≥ s_1 ≥ … ≥ s_{H−1} ≥ 0 and s_0 ≥ 1 (the poisoned square is present).
  There are C(H+W, H) − 1 = **92,377** positions for 9×10.
- **Move.** Choosing a remaining square (r, c) removes every square (r', c') with r' ≥ r and c' ≥ c; the profile
  becomes s'_{r'} = min(s_{r'}, c) for r' ≥ r and s'_{r'} = s_{r'} for r' < r ([KRY] App. A.2). The **action
  index** is a = r·W + c ∈ {0,…,89}. Every remaining square is a legal action, including (0, 0).
- **End.** Choosing (0, 0) loses at once ([KRY] Sec. 3.2: the player forced to take the poisoned square loses; in the
  code, `get_value_and_terminated` returns −1 for the player who took it). In the position {(0, 0)} it is the only
  legal action.
- **Grundy value** (the oracle, [KRY] eq. 4 and App. A.2; `grundy.cpp` skips (0, 0)):
  g(s) = mex{ g(s') : s' reached by a legal move other than (0, 0) }, so g({(0,0)}) = 0. A position is a
  **P-position** (lost for the player to move) iff g(s) = 0, otherwise an **N-position**. An action is **winning**
  at s iff it is not (0, 0) and leads to a P-position. Every N-position has at least one winning action;
  P-positions have none.
- **Facts to check** (all four are claims, Sec. 6): 92,377 positions; 1,739 P-positions and 90,638 N-positions;
  the number of N-positions with exactly w winning actions is 40,147 (w = 1), 39,100 (2), 10,511 (3), 815 (4),
  63 (5), 2 (w ≥ 6); the full board has g = 15 and winning actions {67, 84} ([KRY] Table 6b, ply 0: g = 15, oracle
  best 67, 84). Also 3×4: 34 positions, 7 P-positions; 9×9 full board: g = 20, winning action {10}; 10×11 full
  board with H = 10, W = 11 (a = 11r + c): g = 68, winning action {24} (Table 6a, 6d).

## 3. The AlphaZero pipeline of [KRY] (their code, as we run it)

- **Network** (`resnet.py`): input one 9×10 plane (1 = square present); 3×3 conv + BN + ReLU; B residual blocks of
  width F, each conv–BN–ReLU–conv–BN, add the input, ReLU; policy head (3×3 conv to 32 channels, BN, ReLU, linear
  to 90 logits); value head (3×3 conv to 3 channels, BN, ReLU, linear, tanh). [KRY]: B = 9, F = 128.
  **Ours: B = 4, F = 64.**
- **Search** (`mcts.py`, `MCTSParallel`). At the root: prior = softmax of the policy logits, mixed with Dirichlet
  noise, `(1 − ε)·p + ε·η`, η ~ Dirichlet(α, …, α) over all 90 actions, then multiplied by the legal-action mask and
  renormalized; ε = 0.25, α = 0.3. At other nodes: softmax masked to legal actions and renormalized, no noise. A child
  exists for every action with positive prior. Each simulation descends from the root, at each node choosing the
  child that maximizes
  **U(a) = Q(a) + C·P(a)·√N / (1 + n(a))**,
  where N is the node's visit count, n(a) the child's, P(a) its prior, C = 2, and
  **Q(a) = 1 − (V̄(a) + 1)/2 ∈ [0, 1]** with V̄(a) the child's mean backed-up value from the child's player's view;
  **Q(a) = 0 if n(a) = 0** (an unvisited move counts as a loss). Ties go to the first child in action order. The
  root starts with N = 1, so the t-th simulation of a search runs with N = t at the root. A leaf that is terminal
  backs up +1 for its player to move (the opponent took the poisoned square); otherwise the network value v at the
  leaf is backed up (and the leaf is expanded). Values flip sign at each level going up. The visit counts of the
  root's children after S simulations are the search result; [KRY] S = 800, **ours S = 200**.
- **Self-play and training** (`alphazero.py`): each iteration plays 700 games, 100 at a time; at every move the
  stored policy target is the normalized root visit counts and the move is sampled from the counts raised to the
  power 1/1.25 (temperature 1.25, the whole game). Value target of a stored position = final outcome (+1 / −1)
  for the player to move there. Each iteration trains 4 epochs (Adam, lr 1e-3, weight decay 1e-4, batch 128) on that
  iteration's positions only, loss = cross-entropy(policy, visit distribution) + MSE(value, target), the
  cross-entropy taken against the softmax over all 90 logits (illegal actions included). 10 iterations.
- **AZAL** ([KRY] Sec. 4, App. B.3, `Chomp-Auxiliary/src/alphazero.py`): add λ·L_aux with λ = 1,
  L_aux = mean over the batch's N-positions of −Σ_a q(a|s) log p_θ(a|s), q(a|s) ∝ 1[a winning] + 10⁻³·1[a legal],
  where p_θ is the softmax over all 90 logits ([KRY] p. 5; `F.log_softmax(out_policy, dim=1)`).
- **Parent-value first play** (the search of the fourth arm; the rule of Leela Chess Zero and KataGo, without the
  small reduction they subtract): the same search, except that an untried child gets
  **Q(a) = (V/N + 1)/2** instead of 0, where V and N are the node's own value sum and visit count (from the node's
  player's view; at a search root N starts at 1 and V at 0, so its first value is 1/2). Selection, ties, backups and
  everything else are unchanged.
- **Draw first play** (a control, added 5 Dec): the same search, except that an untried child gets **Q(a) = 1/2**
  (an untried move counts as a draw). **C = 4** (a control): the paper's search with C = 4 in place of 2, in training
  and in scoring.
- **A0GB** (Willemsen, Baier, Kaisers, *Neural Computing and Applications* 34 (2022) 1801–1814, online 2021;
  Sec. 3.3, and Sec. 3.4, Table 1 and Algorithm 2 with n_real = 0, n_sim = ∞): as vanilla, but the value target of a
  stored position is computed from that position's own search tree: from the root, repeatedly move to the child
  with the most visits until reaching a node none of whose children has been visited, or a terminal node; the target
  is that node's mean value, with sign (−1)^depth (root player's view). Ties in visits go to the first child in
  action order (our choice; A0GB does not specify one).

## 4. The experiment

Arms vanilla, AZAL, A0GB and **parentq** (vanilla trained with the parent-value first play of Sec. 3, added on
2 Dec, after the analysis plan was fixed); seeds 0, 1, 2 ([KRY] Table 5 training seeds). Controls (added 5 Dec,
after the first results): **draw** (vanilla trained with draw first play) and **c4** (vanilla trained with C = 4), seeds 0, 1, 2; **vanilla800** and
**parentq800** (vanilla and parentq trained with S = 800), seed 0 only. Settings as in Sec. 3 (B = 4, F = 64,
S = 200; everything else as the release's `config.py`, which agrees with [KRY] Table 5 where the two overlap; C,
epochs, parallel games, weight decay and the optimizer come from `config.py` and `main.py` only). Checkpoints
`model_<i>.pt` after iterations i = 0…9; [KRY] evaluate only the last one. Our driver
`src/train.py` imports their `chomp.py`, `mcts.py`, `resnet.py`; with the same seed and settings its vanilla and AZAL
checkpoints are bit-identical to those of their own `main.py` (checked on a small configuration, with their
`grundy.cpp` compiled from source; our AZAL run had an auxiliary loss of about 3, so the identical checkpoints show
that their auxiliary term was active too).

**Scoring a checkpoint** (`src/evaluate.py`), on every N-position of 9×10:
- *raw network*: prior P(a|s) = softmax of the logits restricted to legal actions; **prior mass on winning moves**
  p_w(s) = Σ over winning a of P(a|s); value v(s).
- *search*: the search of Sec. 3 (with the paper's first play, or the parent-value first play when the result file
  says so) from s with **ε = 0** (no noise, hence deterministic), run to the largest budget in
  a list (25, 50, 100, 200, 400, 800, 1600). Since the choice at each simulation does not depend on the budget, the
  search with budget t equals the first t simulations of the longest one. Each network is scored with the first-play
  rule and C it was trained with, unless its arm name says otherwise (file names below). Recorded: for each budget t, the
  **top move** (most visits after t simulations, lowest action index on ties) and whether it is winning;
  **T_w** = the simulation at which a winning action is chosen at the root for the first time (−1 if never within
  the longest budget); **q_at_T** = max Q over the root's children visited before simulation T_w, with the Q values
  as they stand at the start of simulation T_w (NaN if none).

## 5. The bound (statement)

Consider one node with children a, priors P(a) > 0, Σ P(a) = 1, run with the rule of Sec. 3 (Q ∈ [0, 1], Q = 0
while unvisited, N = t at simulation t). Fix a child w, p = P(w), and let T be the first simulation that chooses w.
- (a) Let q_T be the largest Q among the children visited before simulation T. Then **C·p·√T ≥ q_T**.
  So if some visited child keeps Q ≥ q, then **T ≥ (q/(Cp))²**.
- (a′) With any first-play value: if an untried child's value at the start of simulation T is f_T, then
  **f_T + C·p·√T ≥ q_T** (same proof; f_T = 0 under the paper's rule).
- (b) If every other child's Q stays ≤ q̄ whenever it is visited, then
  **T ≤ max(1, ⌈(2q̄/(Cp))²⌉) + 2(1 − p)/p**.

(a) follows from the selection rule alone, with q_T taken at the start of simulation T, so it must hold on every
search we record.

## 6. Claims to be checked by `verify.py`

1. The facts of Sec. 2 (from an independent solver).
2. For each result file `results/eval/<arm>_s<seed>_it<i>.npz` (format below): every count we report
   (`results/summary.json`) equals the count recomputed from the per-position records and the checker's own oracle:
   positions with a winning top move per budget; positions with T_w ≤ t per budget; the same restricted to
   N-positions with exactly one winning action.
3. Inequality (a′) on every record with T_w ≥ 1 and q_at_T not NaN, with p = the root prior (Sec. 4, computed from
   the checkpoint)
   of `w_first`, the winning action visited first, and f = `f_at_T`: f + C·p·√T_w ≥ q_at_T (f = 0 in files with
   `first_play` = 0, f = 1/2 with `first_play` = 2; C as stored in the file), checked in exact rational arithmetic from the stored float values (the
   stored values are rounded and the prior is recomputed, so a tolerance of 1e-5 is allowed and reported).
4. A random sample of positions (seeded) per result file is re-searched, with the file's first-play rule and C, with the
   authors' `MCTSParallel` (which
   backs up float32 arrays) from the stored checkpoint, root noise off, network outputs computed in eval mode, and
   the recorded top moves and T_w are reproduced. Float rounding can break near-ties differently, so report the
   agreement rate and, for each mismatch, the gap between the two best U values at the step where the runs part.

**Result file format** (numpy .npz, one per checkpoint): `budgets` (int, sorted), `pos` (int32, position indices in
the order of `src/chomp_exact.py`: profiles enumerated lexicographically by s_0 = 1…W, then s_1 = 0…s_0, and so on),
`top` (int16, len(pos) × len(budgets)), `top_is_win` (int8), `T_w` (int32), `q_at_T`
(float32), `w_first` (int16, −1 if none), `f_at_T` (float32: the value an untried root child had at the start of
simulation T_w; 0 under the paper's rule, NaN if T_w = −1), `first_play` (int: 0 = the paper's rule, 1 = parent-value
first play, 2 = draw first play), `C` (float, the exploration constant of the search; a file without it used C = 2), `n_w` (int32, visits to winning actions after the longest budget),
`n_visited`, `q_other_end`, `q_w_end`. The network's outputs are not stored: the prior of an action at a position
is computed from the checkpoint (the authors' ResNet, 4 blocks × 64 channels, CPU, eval mode): softmax of the 90
logits, restricted to the legal actions and renormalised. Floating-point differences between machines are of order
1e-6, so claim 3 allows a tolerance of 1e-5 and reports any record within it.

**File names.** `<stem>.npz` with stem `<arm>_s<seed>_it<i>`; the checkpoint is `runs/<net>/seed_<seed>/model_<i>.pt`
where net = arm, except arm `vanillapq` (vanilla networks searched with parent-value first play: net vanilla) and
`parentqloss` (parentq networks searched with the paper's rule: net parentq). Long-budget files
`results/eval_long/<stem>_long.npz` have the same format on the 5,000 positions of `data/sample_w1_5000.npy`. The
control arms draw, c4, vanilla800 and parentq800 have net = arm; the 800-simulation arms are scored at budgets up to
800, in eight shards `results/eval_shards8/<stem>.shard<k>.npz` (k = 0…7) that are concatenated into
`results/eval/<stem>.npz`.

**Summary format** (`results/summary.json`): for each result file stem `<arm>_s<seed>_it<i>`, an object with
`n_positions` (records in the file), `budgets`, `top_win` (per budget: records whose top move is winning),
`visited` (per budget t: records with 1 ≤ T_w ≤ t), `n_w1` (records at N-positions with exactly one winning
action), `top_win_w1` and `visited_w1` (the same two counts restricted to those records).

5. **Trace measures** (added 5 Dec 2026, after the analysis plan). For each arm and seed, the last self-play log
   `runs/<arm>/seed_<s>/selfplay_<i>.npz` (the largest i present; i = 9 for every run here) holds the training
   self-play of iteration i, played by the networks after iteration i − 1 with root noise and temperature as in Sec.
   3. Every number in `results/traces.json` is recomputed from these files and the checker's own oracle, and every
   record's `action_is_win` is recomputed from `pos` and `action` (Sec. 2: an action is winning iff it is not (0, 0)
   and leads to a P-position). Definitions ([KRY] Table 1, applied to these games): a ply is **labeled** when its
   position is an N-position, and it **follows the oracle** when the move played is winning. Per game, with its plies
   in order of `ply`: **perfect** = no labeled ply whose move is not winning; **chain** = the longest run of
   consecutive 1s in the sequence of `action_is_win` over the labeled plies only (unlabeled plies are left out of the
   sequence, not counted as breaks); **first fail** = the `ply` of the first labeled ply whose move is not winning
   (none for a perfect game). Pooled over the seeds of an arm: `games`; `perfect` (count) and `perfect_share`;
   `labeled` and `match` (counts) and `match_rate` = match/labeled; `chain_mean` and `chain_sd` (sample standard
   deviation, ddof = 1) over all games; `first_fail_mean` and `first_fail_sd` (ddof = 1) over the games that are not
   perfect. Per seed: the same, plus `iteration` and an `opening` object over the records with `ply` = 0: `games`;
   `winning_moves_at_start` (the number of winning actions of the full board, 2); `games_winning_move_tried` (records
   with `T_w` ≥ 0); `winning_valued_below_losing` (among those records, the share with `q_w_end` < `q_other_end`, a
   comparison with NaN counting as not below); `played_move_wins` (mean of `action_is_win`); `top_move_wins` (mean of
   `top_is_win`); `winning_move_never_tried` (share with `T_w` < 0); `best_value_winning_move` and
   `best_value_losing_move` (means of `q_w_end` and of `q_other_end` over the records where each is not NaN). The
   fields that need the search itself (`top_is_win`, `T_w`, `q_w_end`, `q_other_end`) are taken as recorded, with
   consistency checks: `top_is_win` = 1 and `T_w` ≥ 1 only at N-positions, and `T_w` is −1 or ≥ 1.

**Self-play log format** (`runs/<arm>/seed_<s>/selfplay_<i>.npz`, numpy .npz; one entry per move played in that
iteration's self-play; all arrays have the same length): `it` (= i), `game` (game id, unique within the run), `ply`
(0 for a game's first move, then 1, 2, …), `pos` (index of the position before the move, in the order of the result
files), `action` (the move played, a = r·W + c), `action_is_win` (1 if the move played is winning), `top_is_win` (1 if
the most-visited root move at the end of the search is winning), `T_w` (the simulation at which a winning root move
was first picked; −1 if none was, or if the position has no winning move), `q_w_end` and `q_other_end` (the largest
Q of the visited winning / non-winning root moves at the end of the search; NaN if there is none), and fields not
used here (`z`, `y_gb`, `v_net`, `pw_net`, `pw_root`, `p_top_other_net`, `q_at_T`, `n_w`, `n_top`, `n_visited`).
Every game starts from the full board and ends when a player takes (0, 0).

**Trace file format** (`results/traces.json`): `{"definition": text, "arms": {<arm>: {"pooled": {measures},
"per_seed": {"<s>": {"iteration": i, measures, "opening": {…}}}}}}` with the names above.

6. **Trace games of the final networks** (added 5 Dec 2026, after the analysis plan; [KRY] Table 1 is counted on such
   games). For each arm and seed present, `results/play_traces/<arm>_s<s>.npz` holds 100 games that the final network
   `runs/<arm>/seed_<s>/model_<i>.pt` (the largest i present, stored as `iteration`) plays against itself from the
   full board, as [KRY]'s `play.py` does in its mode "ava": at every ply the authors' single-game `MCTS.search` runs
   from the current position with the rules of Sec. 3 for one game (root noise with ε = 0.25 and α = 0.3; the run's
   own first play, stored as `first_play`: "loss" = the paper's rule, "parent" = parent-value first play, "draw" =
   draw first play; exploration constant `C`; `searches` simulations), and the move played is `np.argmax` of the
   returned visit shares (ties to the lowest action). Game g is played after `np.random.seed(g)` and
   `torch.manual_seed(g)`, with `torch.set_num_threads(1)`, the network on CPU in eval mode. Every number in
   `results/play_traces.json` is recomputed from these files and the checker's own oracle, with the definitions of
   claim 5 (labeled, follows the oracle, perfect, chain, first fail; pooled over the seeds of an arm), and every
   record's `action_is_win` is recomputed from `pos` and `action`. Checked from the records alone: every game starts
   at the full board; within a game the plies are 0, 1, 2, … and the position at ply k + 1 is the position at ply k
   after `action`; `action` is legal at `pos`; the last move of each game takes (0, 0) and no earlier move does. Per
   arm, `match_after_first_ply` = (labeled plies with `ply` > 0 whose move is winning) / (labeled plies with `ply` >
   0), pooled over the arm's seeds. Per seed, besides the measures and `iteration`, `searches`, `C` and `first_play`,
   an `opening` object over the records with `ply` = 0: `games`; `winning_moves_at_start` (the number of winning
   actions of the full board, 2); `played_move_wins` (mean of `action_is_win`); `winning_move_tried` (share of records
   with `w_tried` = 1); `winning_valued_below_losing` (among the records with `w_tried` = 1, the share with `q_w_end`
   < `q_other_end`, a comparison with NaN counting as not below; null if there are none); `best_value_winning_move`
   (mean of `q_w_end` over the records with `w_tried` = 1; null if none); `best_value_losing_move` (mean of
   `q_other_end` over all ply-0 records whose value is not NaN). The fields that need the search (`w_tried`,
   `q_w_end`, `q_other_end`) are taken as recorded, with consistency checks: `w_tried` = 1 exactly when `q_w_end` is
   not NaN; `w_tried` = 1 whenever `action_is_win` = 1 (the move played was visited); `w_tried` = 0 at P-positions.
   Finally a replay: the first two games of seed 0 of each arm are played again from the checkpoint as described and
   compared ply by ply with the record. Floating-point differences between machines can change a most-visited move, so
   a mismatch is reported with its arm, game and ply and does not fail the check.

**Trace game format** (`results/play_traces/<arm>_s<s>.npz`, numpy .npz, one entry per ply; all arrays have the same
length): `game` (0–99), `ply` (0 for a game's first move), `pos` (index of the position before the move, in the order
of the result files), `action` (the move played, a = r·W + c), `action_is_win` (bool), `w_tried` (bool: some winning
root move was visited by the end of the search), `q_w_end` and `q_other_end` (the largest Q of the visited winning /
non-winning root moves at the end of the search, on the [0, 1] scale of Sec. 3; NaN if there is none); and the scalars
`iteration`, `run` (the run directory), `first_play`, `C`, `searches`. **File** `results/play_traces.json`:
`{"definition": text, "arms": {<arm>: {"pooled": {measures, "match_after_first_ply"}, "per_seed": {"<s>":
{"iteration", "searches", "C", "first_play", measures, "opening": {…}}}}}}` with the names above.

## 7. What [KRY] report (the comparison point)

On 9×10 with B = 9, F = 128, S = 800, three seeds, 60 full-game self-play traces in all (Table 1; 20 per
checkpoint per the release's readme), each move chosen as the most-visited move of a search that keeps root noise
ε = 0.25 (`play.py`), final checkpoint only: vanilla oracle-match rate
0.609 (487/800 labeled moves), 0/60 perfect traces; AZAL 0.948 (1065/1123), 34/60 perfect. Sampled states (Table 2):
vanilla 0.500 (17/34), AZAL 1.000 (34/34). Our numbers are on all 90,638 N-positions, at reduced scale, with root
noise off, so they are not the same measurement; only our final (iteration 9) checkpoints are set beside these,
and not as improvements on them.
