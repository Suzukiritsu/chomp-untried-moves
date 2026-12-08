# How AlphaZero's search misses winning moves in 9×10 Chomp

Kong, Ram and Yu ([arXiv:2607.08984](https://arxiv.org/abs/2607.08984)) show that vanilla AlphaZero plays strong but
not perfect Chomp. On 9×10, in 60 self-play games of the final networks, 61% of vanilla's moves from winning positions
are winning moves, and with an auxiliary loss built from the oracle (AZAL) the figure is 95%. The paper ends by asking
for search and training procedures that recover oracle-consistent play without an oracle.

I wanted to know whether vanilla's mistakes come from the network or from the search. So I ran the authors' training
code at a smaller scale and scored every trained network on all 90,638 winning positions of the board against the
exact solution, with the search's root noise off.

In positions with a single winning move, 82% of vanilla's misses are positions where its 200-simulation search never
tries the winning move at all. Whether the move gets tried is decided almost entirely by its prior. In the authors'
code, as in the AlphaZero pseudocode that DeepMind published with Silver et al. (2018), a move that has not been tried
counts as a loss, so a move with prior *p* has to wait until its exploration term, 2*p*√*t* at simulation *t*, catches
up with the value *q* of the best move already tried. Talking the search rule through with an AI model, I got four
statements about this wait and what it does to training, and I proved all four (results 1–4 in [the section on the
search rule](#the-search-rule-and-what-i-proved-about-it)). The move cannot be tried before (*q*/2*p*)² simulations,
and for small priors it is tried after about that many if the other moves keep the value *q*. So within *n*
simulations a move needs a prior of at least *q*/(2√*n*) before it is tried at all, and under that condition, for
large *n*, a prior a little above it is enough. In the data, the prior cutoff falls roughly like 1/√*n* between 25 and
400 simulations for all twelve networks, a little faster in fact (fitted exponents −0.58 to −0.52). Its level is about
what the networks' own values predict for vanilla, AZAL and parent value, while A0GB's values predict a higher cutoff
than it shows.

The same conversation brought up first-play urgency, which Leela Chess Zero and KataGo use: an untried move gets the
position's own current value instead of a loss. I added it as a fourth way of training, with the reduction those
programs subtract set to 0. Networks trained this way pick a winning move in 68% of winning positions, against 48% for
vanilla and 82% for AZAL. So without an oracle it closes about 60% of the gap between vanilla and AZAL. Each of the
three seeds also beats the vanilla network trained from the same initial weights. Two controls test where the gain
comes from ([controls](#controls)). Counting an untried move as a draw does as well, 69%, and doubling the exploration
constant reaches 64%. What these share with the parent's value is that self-play tries moves with small priors. On the
positions the networks' own self-play reaches, the gain is smaller, about a third of AZAL's. On the paper's own
measure, games that each final network plays against itself from the full board, 73% of the moves made from winning
positions are winning moves, against 53% for vanilla and 99% for AZAL at this scale, so the gain there is about 44% of
AZAL's. Still, no game of the new rule is perfect. Its search tries a winning first move in every game, but in all but
one of 300 games it values that move below a losing one, so every game opens with a losing move. The new rule's
networks pick a winning top-prior move in about as many won positions as AZAL's (61% against 62%), but their value
estimates are worse. Trained with the paper's 800 simulations per move, one network of the new rule and one of vanilla
give 74% and 65% on all winning positions (76% and 69% when searched with 800) and 75% and 59% on the paper's measure,
again with no perfect game. On their own training games the order is reversed, with Match 0.54 against 0.57, and the
search picks the single winning move at 71% and 72% of the positions those games reach.

I also tried greedy-backup value targets (A0GB, Willemsen et al.). They left vanilla where it was, at 48%, in my
implementation and at this scale, with a wide spread between seeds (36% to 55%).

## Setup

- Code: the authors' release
  ([anonymous.4open.science/r/AlphaZero-Auxiliary-Loss-F74E](https://anonymous.4open.science/r/AlphaZero-Auxiliary-Loss-F74E/)).
  Their `chomp.py`, `mcts.py` and `resnet.py` are used unchanged, and `src/train.py` drives them. With the same seed
  and settings it reproduces the checkpoints of their own `main.py` bit for bit, for vanilla and for AZAL, on a small
  configuration (`scripts/check_driver.sh`).
- Scale: as in the paper's Table 5, except for a smaller network and search, 4 residual blocks of 64 channels and
  200 simulations per move against 9 × 128 and 800 in the paper. Each network trains for 10 iterations of 700
  self-play games, with seeds 0, 1 and 2.
- Four ways of training:
  - vanilla;
  - AZAL, the paper's auxiliary loss with λ = 1;
  - A0GB, whose value target for each position is the greedy backup of that position's own search tree instead of
    the game's outcome;
  - parent value: vanilla with first-play urgency set to the parent's current value with reduction 0, where the
    paper's code uses a loss. Leela Chess Zero and KataGo subtract a reduction that they tune; I did not tune it.
- Controls, added after the first results (`jobs/train_controls.sh`): vanilla with an untried move counted as a draw
  (value 1/2) instead of a loss; vanilla with *C* = 4 instead of 2, in training and in scoring; and vanilla and parent
  value trained with 800 simulations per move, as in the paper, for seed 0 only.
- The analysis plan (`analysis/PLAN.md`) was fixed before any network was scored. The parent-value arm and its
  cross-scorings, the controls, and the baseline, margin, example and trace scripts (`src/baselines.py`,
  `src/gap.py`, `src/example.py`, `src/traces.py`, `src/play_traces.py`) were added after it.
- Exact solution: `src/chomp_exact.py` solves 9×10 Chomp. Of its 92,377 positions, 1,739 are lost for the player to
  move and 90,638 are won, and 40,147 of the won ones have exactly one winning move. It agrees with the authors'
  `grundy.cpp` on every position, in Grundy values and in sets of winning moves (`scripts/check_oracle.sh`, output in
  `results/oracle_check.txt`).
- Scoring: for each final network I ran the authors' search on every won position, with root noise off so that it is
  deterministic, and recorded the most-visited move after 25, 50, 100, 200 and 400 simulations and the simulation at
  which a winning move is first tried. This is not the paper's measure, which follows games of the final networks from
  the full board with root noise on. That measure is reported too, under the paper's trace measures below.

## Results

**Won positions where the search's most-visited move after 200 simulations wins** (mean of three seeds, seed range
in brackets)

| network trained as | searched with the paper's rule (untried = loss) | searched with untried = parent's value |
|---|---|---|
| vanilla | 48% (43–54) | 54% (50–60) |
| AZAL (oracle) | 82% (81–83) | not run |
| A0GB | 48% (36–55) | not run |
| parent value | 68% (67–69) | 68% (67–70) |

The closest measure in the paper is its Table 2. It samples 36 positions of 9×10 Chomp across three seeds, 34 of them
with an oracle-best move, and its full-scale vanilla networks match the oracle in 17 of these (0.500) and AZAL in all
34.

Most of the parent-value gain is in the trained network. Searched with the paper's own rule, the parent-value networks
still reach 68%, while vanilla networks searched with the new rule reach 54%. A likely reason is in self-play. A
winning move the search never tries gets no visits, so it has no weight in the policy target at that position. In a
model of one position whose priors are free logits, the training step then lowers that move's logit, though its prior
can still rise if the top move's prior falls further. Result 4 covers the case where every move except the top-prior
one starts below the cutoff *q*/(*C*√*n*) and the top-prior move keeps its value: without root noise, the search then
tries only the top-prior move in every round, and the winning move's prior falls in every round and tends to 0. Real
searches usually try several moves, a case result 4 does not cover, self-play here uses root noise (ε = 0.25), and I
did not measure the priors of never-tried moves directly. In the last iteration's self-play (played by the networks
after iteration 8), at positions with one winning move, vanilla's search never tried the winning move in 30% of its
searches, and the parent-value arm's in about 1%. The raw networks show the same thing:

**The trained networks themselves** (mean of three seeds, seed range in brackets)

| network trained as | winning move tried within 200 simulations (one winning move) | top-prior move wins | sign of the value right | winning move never tried in last self-play (one winning move) |
|---|---|---|---|---|
| vanilla | 52% (46–55) | 31% (24–36) | 66% (55–74) | 30% (24–36) |
| AZAL (oracle) | 85% (84–86) | 62% (59–65) | 70% (67–74) | 1.7% (1.4–1.8) |
| A0GB | 54% (49–59) | 38% (31–49) | 75% (74–78) | 29% (24–31) |
| parent value | 96% (94–97) with its own rule, 77% (76–77) with the paper's | 61% (60–62) | 61% (57–64) | 1.2% (0.3–2.2) |

The parent-value networks' top-prior move wins about as often as AZAL's and twice as often as vanilla's, but their
value head is no better than vanilla's.

On the positions the last iteration's self-play reached, with root noise on, the search picks the single winning move
in 64% of them for vanilla, 74% for the parent-value arm and 95% for AZAL. Each arm is scored on its own self-play
positions, so the three sets differ. There the new rule closes only about a third of the gap.

**The paper's trace measures.** The paper's Table 1 scores games that each final network plays against itself from the
full board. Section 4 of the paper describes its self-play trace rollouts as deterministic. In the authors' `play.py`
(mode `ava`, lines 56–64), every move calls `MCTS.search`, which mixes Dirichlet noise into the root priors with the
training settings (`mcts.py`, lines 75–76), and the most-visited move is played. So the games differ from one another,
as the paper's own figures also show: 34 perfect AZAL games of 60, from 20 games per seed, could not come from
identical games. Match is the share of moves made from winning positions that are winning moves, Perfect the share of
games with no losing move from a winning position, Chain the mean longest run of winning moves from winning positions,
and FirstFail the mean ply of the first such mistake in the games that have one. I played 100 such games with each
final network, so 300 per way of training, with the paper's root noise and each network's own search rule and budget
of 200 simulations (`src/play_traces.py`, output in `results/play_traces.json`):

| network trained as | Match | Perfect | Chain | FirstFail |
|---|---|---|---|---|
| vanilla | 0.529 (2,529 of 4,779) | 0 of 300 | 7.70 | 0.00 |
| AZAL (oracle) | 0.994 (5,275 of 5,309) | 276 of 300 | 16.95 | 16.67 |
| A0GB | 0.501 (1,949 of 3,892) | 0 of 300 | 5.96 | 0.00 |
| parent value | 0.732 (3,036 of 4,149) | 0 of 300 | 9.74 | 0.00 |

The paper's own figures, from 60 games of its final full-scale networks, are 0.609 and 0 of 60 perfect for vanilla and
0.948 and 34 of 60 for AZAL. On this measure the small AZAL networks here do better than the paper's, and I have not
looked into why, so I compare the ways of training here only with each other. On Match the parent-value networks close
44% of the gap between vanilla and AZAL, but none of their games is perfect. They all go wrong at the first move. The
full board has two winning first moves. Vanilla's search tries one of them in 9 of its 300 games, and A0GB's in 11.
The parent-value search tries one in every game, but in 299 of the 300 games it ends its search valuing it below the
best losing move (mean values per seed 0.50–0.53 against 0.55–0.58), so every one of its games opens with a losing
move. AZAL's opens with a winning move in every game. From the second move on, Match is 0.565 for vanilla, 0.789 for
parent value and 0.993 for AZAL.

The same measures counted on the last iteration's training self-play give the same picture with a smaller gain. Those
are 700 games per seed, played by the networks after iteration 8 with moves sampled from the visit counts as in
training (`src/traces.py`, output in `results/traces.json`). There Match is 0.484 for vanilla, 0.551 for parent value,
0.902 for AZAL and 0.453 for A0GB, with 0, 5, 712 and 0 perfect games of 2,100. The controls give 0.570 for draws and
0.523 for *C* = 4 (6 and 0 perfect games of 2,100), and the 800-simulation runs 0.573 for vanilla and 0.540 for parent
value (5 and 0 perfect games of 700), so on this measure, at the paper's budget, the parent-value rule does not beat
vanilla.

I also asked whether more simulations close the gap. They don't, because vanilla gains about as much as AZAL. From 25
to 400 simulations vanilla's share rises from 42% to 51% (AZAL from 74% to 84%, parent value from 65% to 70%). On a
random sample of 5,000 positions with one winning move, going from 200 to 1,600 simulations raises vanilla's share
from 41% to 48% (AZAL from 77% to 83%, parent value from 65% to 69%). At 1,600 simulations vanilla's search still
never tries the winning move in 37% of these positions, and the parent-value search in 0.2%.

### Controls

The parent-value rule changes two things at once. An untried move no longer counts as a loss, and its value follows
the search. The controls separate this from simpler changes. Each network is scored as above, with its own rule and
constant (mean of three seeds, seed range in brackets; the 800-simulation runs are seed 0 only):

| network trained as | won positions, most-visited move after 200 simulations wins | winning move tried within 200 simulations (one winning move) | top-prior move wins | misses with one winning move where it is never tried | Match in the trace games |
|---|---|---|---|---|---|
| vanilla | 48% (43–54) | 52% (46–55) | 31% (24–36) | 82% (75–86) | 0.529 |
| parent value | 68% (67–70) | 96% (94–97) | 61% (60–62) | 12% (8–18) | 0.732 |
| untried = draw | 69% (67–72) | 94% (93–95) | 60% (56–62) | 18% (15–19) | 0.628 |
| vanilla with *C* = 4 | 64% (63–66) | 76% (75–78) | 52% (50–56) | 58% (58–59) | 0.587 |
| vanilla, 800 simulations | 65% | 69% | 44% | 77% | 0.589 |
| parent value, 800 simulations | 74% | 97% | 60% | 12% | 0.753 |

Counting an untried move as a draw does as well as the parent's value on all won positions, and doubling *C* gets
about four fifths of the way. In the terms of result 3, the draw value lowers the margin that holds a move back from
*q* to *q* − 1/2, which is at most 0 whenever no tried move is valued above a draw, and doubling *C* halves the prior
cutoff *q*/(*C*√*n*). Both let self-play try moves with small priors. Since each network is searched with its own
rule, the raw networks give the cleanest comparison. Their top-prior move wins in 60% of won positions for draws and
52% for *C* = 4, against 31% for vanilla and 61% for parent value. In the last iteration's self-play, at positions
with one winning move, the search never tried the winning move in 1.5% of its searches for draws and 12% for *C* = 4,
against 30% for vanilla and 1.2% for parent value. So the gain seems to come from trying those moves, and not from the
parent's value in particular.

On the paper's trace measure the order is different. Match is 0.73 for parent value, 0.63 for draws and 0.59 for
*C* = 4, though the seeds spread widely here (0.64–0.80, 0.58–0.66 and 0.45–0.74). No game of any control is perfect,
and every one opens with a losing move. The draw networks' search tries a winning first move in every game and values
it below a losing one in every game, as the parent-value search does.

Training with 800 simulations per move, as in the paper, halves the cutoff in self-play in the same way, since *C*√*n*
doubles. The vanilla network trained so picks a winning move in 65% of won positions when searched with 200
simulations and in 69% with 800, against 48% for the vanilla network of the same seed trained with 200. The
parent-value network of the same seed trained with 800 simulations gets 74% with 200 and 76% with 800, so trained at
the paper's budget the rule adds about 9 points when searched with 200 simulations and 7 when searched with 800, where
trained with 200 it adds 20 (68% against 48% for seed 0). In the last iteration's self-play, at positions with one
winning move, vanilla's search never tried the winning move in 16% of its searches with 800 simulations (31% for the
same seed with 200), and the parent-value search in 0.2%. In the trace games, played with each network's own budget of
800 simulations, Match is 0.75 for parent value against 0.59 for vanilla, and no game is perfect. Both searches try a
winning first move in every game and value it below a losing one. On the training games of the last iteration the
order is reversed, 0.54 against 0.57, and on the positions those games reach the search picks the single winning move
in 71% for parent value against 72% for vanilla. With one seed each, these runs are only a first look at the paper's
budget.

### What decides whether the winning move is tried

I looked at the 40,147 positions with one winning move *w*, and among them at those where *w* is not the network's
top-prior move (between 17,000 and 32,000, depending on the network). Whether the search tries *w* within *n*
simulations is almost entirely decided by *w*'s prior *p*. The best single cutoff on *p*, fitted to the data at each
budget, agrees with the search on 96–99% of these positions, while always guessing the more common outcome gets
51–89%.

Results 1 and 2 below say where the cutoff should sit. The move *w* cannot be tried before *C p* √*t* reaches the
value *q* of the best move already tried, and for small priors, if the other moves keep that value, it is tried at
about that point. So with *n* simulations the cutoff should be about *q*/(*C*√*n*). For budgets from 25 to 400, the
fitted cutoff times √*n* stays between 0.28 and 0.36 for all twelve networks searched with the paper's rule, and a
least-squares fit of the cutoff against *n* gives exponents between −0.58 and −0.52, against −1/2 from the bounds.

I also estimated *q*/*C* directly. For each position let *q̂* be the network's value of the best losing move whose
prior is at least *p*. The median of *q̂*/*C* is 0.27–0.31 for the vanilla, AZAL and parent-value networks and
0.39–0.42 for A0GB. Used position by position with no fitting, the rule "*w* is tried within *n* simulations when
(*q̂*/2*p*)² ≤ *n*" agrees with the search on 93–98% of these positions. That is a little below the fitted cutoff, so
the value term does not sharpen the prediction beyond the prior. The bounds explain the 1/√*n* scaling. They tie the
level to *q*/*C* only as priors go to 0 (result 2). At the priors seen here, I only observed in the data that the
level is close to *q*/*C*.

An example, from the vanilla network of seed 0. In the position with row lengths 10, 10, 9, 9, 9, 5, 4, 1 (57 legal
moves), the only winning move takes the square in row 0, column 2, leaving two columns of heights 8 and 7. The network
gives that move prior *p* = 0.01355 and puts half of its prior on a single losing move. At simulation 200 the winning
move's exploration term is 2*p*√200 ≈ 0.38, too small to compete with the moves already tried, and the search first
tries it at simulation 489. At that moment the best move tried so far has value *q* ≈ 0.5825, so the lower bound
(*q*/2*p*)² is about 462 simulations, just below the actual 489. The upper bound of result 1 is far above this. It
uses the largest value any other move reaches before the first try, which is at least *q* here, so it is at least 4 ×
462 + 2(1 − *p*)/*p*, about 1,990 simulations. The bounds alone leave the first try anywhere between 462 and 1,990. In
the data it comes just above the lower bound, and this is typical. On the 5,000-position sample, the search of this
network first tries the winning move between simulations 200 and 1,600 in 499 positions, and the first try comes at
1.06 times the lower bound in the median position, with quartiles 1.03 and 1.13 (`src/example.py`).

### Where the misses come from

Positions with one winning move where the search's top move after 200 simulations does not win, split by what
happened to the winning move (values read at the end of a 400-simulation search):

| network trained as | never tried in 200 simulations | tried, but valued no higher than the best losing move | the rest |
|---|---|---|---|
| vanilla | 82% (75–86) | 13% (10–19) | 5% (4–6) |
| AZAL | 65% (61–68) | 19% (17–23) | 16% (14–17) |
| A0GB | 80% (72–86) | 17% (10–23) | 4% (3–4) |
| parent value | 12% (8–18) | 80% (78–85) | 8% (5–12) |

Over all 40,147 positions with one winning move, the parent-value networks with their own rule try the winning move
within 200 simulations in 96% of them, against 52% for vanilla. Both the rule and the networks contribute. The
parent-value rule alone takes the vanilla networks from 52% to 66%, and the paper's rule takes the parent-value
networks down to 77%. Result 3 fits the rule's part, though only through its lower bound. At the winning move's first
try, the margin that sets that bound has median 0.04–0.09 under the parent-value rule and 0.48–0.55 under the paper's
rule (`src/gap.py`). The upper bound depends on the largest margin before the first try, which I did not record. The
remaining misses are mostly the value network failing to recognise the winning move once it is tried.

## The search rule, and what I proved about it

The rule in the authors' code: at the *t*-th simulation through a node, the search picks the child *a* that maximises
*Q*(*a*) + *C* *P*(*a*) √*t* / (1 + *n*(*a*)). Here *P*(*a*) is the prior, *n*(*a*) the number of times *a* has been
picked so far and *Q*(*a*) ∈ [0, 1] its mean value, with *Q*(*a*) = 0 (a loss) while *n*(*a*) = 0, and *C* = 2. This
is `get_ucb` in the authors' `mcts.py` (lines 34–39); *C* = 2 is set in their `config.py` (line 14), and the paper's
Table 5 does not list it. Fix a child *w* with prior *p*, and let *T* be the simulation at which it is first picked.

I proved the following four statements. Short proofs of results 2–4 are in [PROOFS.md](PROOFS.md). Orseau and Munos
(2024) use the same square-root effect for lower bounds on UCT-style search.

1. When a move is first tried. If a child picked before *w* has value at least *q* > 0 at simulation *T*, then
   *T* ≥ (*q*/(*C p*))². If every other child, once picked, keeps value at most *q̄* > 0, then
   *T* ≤ ⌈(2*q̄*/(*C p*))²⌉ + 2(1 − *p*)/*p*. The first part is the selection rule at the moment of the first try.
   For the second, once *C p* √*t* ≥ 2*q̄*, a child *b* ≠ *w* picked at simulation *t* before *w*'s first try has
   1 + *n*(*b*) ≤ 2*P*(*b*)/*p*, and these counts add up to at most 2(1 − *p*)/*p*.
2. The lower bound is sharp for small priors. If every other child keeps the same value *q* once picked, then for
   every ε > 0 there is a constant *K*, depending only on ε, with *T* ≤ (1 + ε)(*q*/(*C p*))² + *K*/*p*, whatever the
   other priors are. Once *p* is below 1/*k* for a node with *k* children, *w* is not the first child picked, so the
   lower bound of result 1 applies and *T*/(*q*/(*C p*))² → 1 as *p* → 0. With *n* simulations, the prior a move
   needs before it is tried is *q*/(*C*√*n*) to leading order: the cutoff falls like 1/√*n*, at level *q*/*C*.
3. Valuing untried moves differently. Suppose an untried move gets a value *f*ₜ instead of 0 at simulation *t*, the
   same for every untried move but free to change from one simulation to the next. If at the first try (*t* = *T*)
   some move already tried stands γ > 0 above *f*ₜ, then *T* > (γ/(*C p*))². If at no simulation before the first try
   a tried move stands more than Δ > 0 above *f*ₜ, then *T* ≤ (1 + ε)(Δ/(*C p*))² + *K*/*p*, with the *K* of result 2,
   and if no tried move ever stands above *f*ₜ before the first try, the move is tried within 1/*p* simulations. So
   the lower bound depends on the margin at the first try, and the upper bound on the largest margin over all
   simulations before it. The parent-value rule sets *f*ₜ to the position's own current value. At the root this is
   (1/2 + Σ *n*(*b*) *Q*(*b*))/*t*, an average of 1/2 and the tried moves' values weighted by their visits, because
   the authors' code does not use the network's value of the root. A move is then held back only by how far the best
   tried move stands above that average. In the scoring runs, at the winning move's first try, this margin has median
   0.48–0.55 under the paper's rule (where it is *q* itself) and 0.04–0.09 under the parent-value rule, where it is at
   most 0 in 4–22% of first tries (`src/gap.py`).
4. In a one-position model without root noise, training does not repair it. Take one position whose priors are a
   softmax of free logits, and model one round of training as a search of *n* simulations followed by one gradient
   step of AlphaZero's policy loss towards the visit shares. If the move with the strictly highest prior keeps a value
   of at least *q* once picked and every other move has prior below *q*/(*C*√*n*), the search picks only that move,
   every other prior falls, and both conditions on the priors hold again in the next round. So if that move keeps its
   value in every round, a winning move below the cutoff is never tried, and its prior tends to 0. Root noise can
   break this loop. Danihelka et al. (2022) point out that AlphaZero can fail to improve its policy when it does not
   visit every action at the root, and result 4 shows this in a small model.

A random check on 6,000 synthetic nodes (`analysis/bound_check.py`, output in `results/bound_check.txt`) confirms both
bounds of result 1. The lower bound also holds on all 849,962 first tries recorded in the scoring runs, as it must,
since it is the selection rule at the moment of the first try.

## What this says about the paper's question

The paper's discussion ends by saying that recovering exact play reliably may require stronger supervision, better
search control, or both. At this scale, most of vanilla's misses on won positions are winning moves the search never
tries. Counting an untried move as a loss holds back a winning move with a small prior until its exploration term
catches up with the best value tried (results 1 and 2), and in a one-position model where every other move starts
below the cutoff and the top-prior move keeps its value, training without root noise never tries such a winning move,
and its prior tends to 0 (result 4). Grill et al. (2020) and Gumbel AlphaZero (Danihelka et al., 2022) address this
problem in general. On Chomp, with the exact solution, it can be counted position by position. Changing the first-play
value during self-play, to the parent's value or to a draw, gives networks whose top-prior move wins about as often as
AZAL's (60–61% of won positions against 62%), without an oracle, and doubling *C* gets most of the way, so what
matters seems to be that self-play tries moves with small priors. On the positions self-play reaches the parent-value
rule closes only a third of the gap, and on the paper's trace measures it raises Match from 0.53 to 0.73 but makes no
game perfect, because the search still values the winning first move below a losing one. The value network's judgement
once a winning move is tried remains the weak point. The paper's Section 7 describes self-play as a moving target,
which may be part of the reason. The next step I would take needs no training: score the paper's own full-scale 9×10
and 10×11 networks on every won position, as here, with and without the exact values in the search. That would show
whether untried moves still cause most misses at the paper's scale and how much of the gap is the value network's, and
it would replace the paper's finite sample of positions by all of them, which its Discussion names as a limitation. If
untried moves still matter there, I would compare the first-play rule with Gumbel AlphaZero's root search at the
paper's scale, with three seeds, the comparison fixed in advance and the paper's trace measures including Perfect. The
one 800-simulation network of each here shows a smaller gain, and none on its training games, so this is open.
Go-Exploit and value targets that need no oracle would come after that, measured against what the exact values give.
A0GB's greedy backups, the one value-target change I tried, did not help. On the theory side, I would like to know
what root noise does to the loop of result 4.

## Limits

The networks and the search budget are smaller than the paper's, each arm has three seeds (the 800-simulation controls
one), and I tested one board size. My main measure scores every won position with noise off. On the paper's measure,
games of the final networks with noise on, the gain in Match is smaller, and no game of the new rule is perfect. I did
not tune the reduction that Leela Chess Zero and KataGo subtract, and at the root the rule averages with 1/2 where
Leela would use the network's value. The bounds are about the first try only; whether the search then prefers the move
depends on the value network. Result 2 is about small priors, and at the priors seen here result 1 brackets the first
try only loosely. Result 4 is a model of one position, not of training a network on many, and it covers only searches
that try the top-prior move alone.

## How to check

```bash
git clone https://github.com/Suzukiritsu/chomp-untried-moves && cd chomp-untried-moves
python3 -m venv .venv && .venv/bin/pip install torch numpy
scripts/get_paper_code.sh                                   # the authors' chomp.py, mcts.py, resnet.py
.venv/bin/python src/chomp_exact.py 9 10 data/chomp_9x10.npz
.venv/bin/python verify.py --long results/eval_long
```

`verify.py` uses no code from `src/` and works from the definitions in `PROBLEM.md`. The only project code it runs is
the authors' own `chomp.py`, `mcts.py` and `resnet.py`. It solves Chomp again with its own code, recounts every number
in `results/summary.json` from the per-position records, checks the bound's inequality on every recorded first try in
exact arithmetic, and re-runs the authors' search from the published checkpoints on a random sample of positions. It
also recounts every number in `results/traces.json` and `results/play_traces.json` from the game records and checks
that every recorded game is a legal game of Chomp. Last, it plays the first two trace games of seed 0 of each way of
training again from its checkpoint and reports any move that differs from the record. It ends with `ALL PASS`.
`results/verify_full.txt` is the output of one full run on the cluster (`jobs/verify_full.sh`, which first makes the
same slim copies of the result files as those published here, in `results_pub/`). All 1,479 of its checks passed (the
run took 47 minutes), and every replayed game matched its record move for move. `scripts/check_driver.sh` re-checks
the bit-for-bit match with the authors' training script, and `scripts/check_oracle.sh` the exact solution against
their `grundy.cpp`.

Files: `results/eval/<arm>_s<seed>_it9.npz` holds the per-position records for all won positions (`vanillapq` =
vanilla networks searched with the parent-value rule, `parentqloss` = parent-value networks searched with the paper's
rule, `draw`, `c4`, `vanilla800` and `parentq800` = the controls); `results/eval_long/` holds the 5,000-position
sample searched to 1,600 simulations; `results/play_traces/<arm>_s<seed>.npz` holds every move of the trace games;
`results/analysis.json`, `results/baselines.json`, `results/gap.json`, `results/example.json`, `results/traces.json`
and `results/play_traces.json` hold every number above (written by `src/analyze.py`, `src/baselines.py`, `src/gap.py`,
`src/example.py`, `src/traces.py` and `src/play_traces.py`); `runs/<arm>/seed_<s>/model_9.pt` are the final networks
and `selfplay_9.npz` their last iteration's self-play.

## Tools

Code written with Claude Code.

## References

- B. Kong, T. Ram, T. Y. Yu. AlphaZero in Sparsely Rewarded Games: Limits and Auxiliary Supervision.
  arXiv:2607.08984 (2026).
- D. Willemsen, H. Baier, M. Kaisers. Value targets in off-policy AlphaZero: a new greedy backup. Neural Computing
  and Applications 34 (2022) 1801–1814.
- J.-B. Grill et al. Monte-Carlo Tree Search as Regularized Policy Optimization. ICML (2020).
- I. Danihelka, A. Guez, J. Schrittwieser, D. Silver. Policy improvement by planning with Gumbel. ICLR (2022).
- D. Silver et al. A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play.
  Science 362 (2018) 1140–1144. Its pseudocode, published with the supplementary materials, gives an unvisited node the
  value 0 on a [0, 1] scale (`Node.value`, `backpropagate`).
- L. Orseau, R. Munos. Super-Exponential Regret for UCT, AlphaGo and Variants. arXiv:2405.04407 (2024).
- D. J. Wu. Accelerating Self-Play Learning in Go (KataGo). arXiv:1902.10565 (2019).
- Leela Chess Zero, "AlphaZero primer" (first play urgency). https://draft.lczero.org/dev/lc0/search/alphazero
