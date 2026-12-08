# Short proofs of results 2–4

Notation as in the README's section on the search rule. A node has children a with priors P(a) > 0 summing to 1.
Before simulation t (t = 1, 2, …) child a has been picked nₜ(a) times, so the counts add up to t − 1. A child picked
at least once has a value Qₜ(a) ∈ [0, 1], which may change from one simulation to the next; a child not yet picked
has Qₜ(a) = fₜ, the same number for every unpicked child (fₜ = 0 in the authors' code). Simulation t picks a child
that maximises

  Uₜ(a) = Qₜ(a) + C P(a) √t / (1 + nₜ(a)),

with ties broken in any way. Fix a child w with prior p, and let T be the first simulation that picks w. For a child
b ≠ w that has been picked before simulation t, call Qₜ(b) − fₜ its margin at t.

## Two facts behind results 2 and 3

**Fact 1 (lower bound).** If some child b picked before simulation T has margin at least γ > 0 at T, then
T > (γ/(C p))².

*Proof.* At simulation T, w has not been picked, so U_T(w) = f_T + C p √T. Simulation T picks w, so

  f_T + C p √T = U_T(w) ≥ U_T(b) = Q_T(b) + C P(b) √T / (1 + n_T(b)) > Q_T(b) ≥ f_T + γ.

Hence C p √T > γ, that is, T > (γ/(C p))². ∎

**Fact 2 (upper bound).** Suppose every child b ≠ w has margin at most Δ at every simulation t < T at which it has
already been picked (every t, if w is never picked). Then w is picked, and

- if Δ ≤ 0, then T ≤ 1/p;
- if Δ > 0, then for every ε > 0, T ≤ (1 + ε)(Δ/(C p))² + K(ε)/p with K(ε) = 1 + 1/(1 − 1/√(1 + ε)),

whatever the number of children, their priors and the tie-breaking. The same constant K(ε) is used in results 2 and 3.

*Proof.* Choose c ∈ (0, 1] and an integer r ≥ 1 such that p − Δ/(C√s) ≥ c p for every s ≥ r. When Δ ≤ 0, c = 1 and
r = 1 work. When Δ > 0, take c = 1 − 1/√(1 + ε) and r = ⌈(1 + ε)(Δ/(C p))²⌉: for s ≥ r, Δ/(C√s) ≤ p/√(1 + ε).

*Step 1: a pick before T leaves a small count.* Let r ≤ s < T, and let simulation s pick b ≠ w. Since w is unpicked,
Uₛ(b) ≥ Uₛ(w) = fₛ + C p √s.

- If b had not been picked before, then Qₛ(b) = fₛ, so P(b) ≥ p, and after the pick nₛ₊₁(b) = 1 ≤ P(b)/p ≤ P(b)/(c p).
- Otherwise its margin is at most Δ, so Δ + C P(b) √s / (1 + nₛ(b)) ≥ C p √s. Dividing by C√s,

    P(b) / (1 + nₛ(b)) ≥ p − Δ/(C√s) ≥ c p,  so  nₛ₊₁(b) = 1 + nₛ(b) ≤ P(b)/(c p).

*Step 2: counting.* Suppose first that T exists and T ≤ r. Then the bounds below hold, since r < (1 + ε)(Δ/(C p))² + 1
when Δ > 0, and r = 1 ≤ 1/p when Δ ≤ 0. Otherwise T > r or w is never picked; let t > r be any simulation with t ≤ T
(any t > r at all, if w is never picked). Take a child b ≠ w. If no simulation from r to
t − 1 picks b, then nₜ(b) = nᵣ(b). If one does, then nₜ(b) = nₛ₊₁(b) ≤ P(b)/(c p) for the last such simulation s.
Either way nₜ(b) ≤ nᵣ(b) + P(b)/(c p). Since w is not picked before simulation t, nₜ(w) = nᵣ(w) = 0, so adding over
all b ≠ w,

  t − 1 ≤ (r − 1) + (1 − p)/(c p).

So w cannot stay unpicked for ever: T exists and T ≤ r + (1 − p)/(c p). When Δ ≤ 0 this is 1 + (1 − p)/p = 1/p. When
Δ > 0, r < (1 + ε)(Δ/(C p))² + 1 and 1 ≤ 1/p, so T < (1 + ε)(Δ/(C p))² + (1 + 1/c)/p = (1 + ε)(Δ/(C p))² + K(ε)/p. ∎

## Result 2

Here fₜ = 0 and every child b ≠ w has value q > 0 once picked, so its margin is q at every simulation after its first
pick.

**Upper bound.** Fact 2 with Δ = q: T exists and T ≤ (1 + ε)(q/(C p))² + K(ε)/p, and K(ε) depends only on ε.

**Lower bound.** If w is not picked at simulation 1, the child picked there has margin q at T, so Fact 1 with γ = q
gives T > (q/(C p))². This is the case whenever p < 1/k in a node with k children: at simulation 1 every child is
unpicked and U₁(a) = C P(a), so the search picks a child with the largest prior, which is at least 1/k > p.

**The ratio tends to 1.** Write τ = (q/(C p))² and suppose w is not picked at simulation 1. The two bounds give

  1 < T/τ ≤ 1 + ε + K(ε)/(p τ) = 1 + ε + K(ε) C² p / q².

Given ε′ > 0, take ε = ε′/2 and p₀ = ε′ q² / (2 K(ε) C²). Then 1 < T/τ < 1 + ε′ whenever p < p₀, whatever the other
children and their priors are. So T/(q/(C p))² → 1 as p → 0.

**The cutoff.** Let N be the number of simulations. If p ≤ q/(C√N) and w is not picked at simulation 1, then τ ≥ N, so
T > N: w is not tried within N simulations. If p ≥ (1 + δ) q/(C√N) for some δ > 0, take ε = δ in the upper bound and
write K = K(δ). Since τ ≤ N/(1 + δ)² and 1/p ≤ C√N / ((1 + δ) q),

  T ≤ N/(1 + δ) + K C √N / ((1 + δ) q),

which is at most N as soon as √N ≥ K C/(δ q). So for every N ≥ N₀ = (K C/(δ q))², w is tried within N simulations.
So for large N the prior a move needs to be tried within N simulations (when it is not the first pick) lies between
q/(C√N) and (1 + δ) q/(C√N), for any δ > 0: to leading order the cutoff is q/(C√N).

## Result 3

Fact 1 is the first statement of result 3: if a tried move stands γ > 0 above fₜ at the first try, then T > (γ/(C
p))². Fact 2 gives the other two: if no tried move stands more than Δ > 0 above fₜ at any simulation before the first
try, then T ≤ (1 + ε)(Δ/(C p))² + K(ε)/p with the same K(ε) as in result 2; and if none stands above fₜ at all (Δ =
0), then T ≤ 1/p. Under the paper's rule fₜ = 0 and the margin of a tried move is its value, as in result 2. Under the
parent-value rule fₜ is the position's own current value, and only the excess of a tried move's value over it holds
the untried move back.

## Result 4

**The model.** The priors are P(a) = exp(θₐ)/Σ_b exp(θ_b) for real logits θₐ. One round of training runs a search of
N simulations with fₜ = 0, starting from zero counts; takes the visit shares πₐ = n_{N+1}(a)/N; and sets
θ′ₐ = θₐ + η(πₐ − P(a)) with η > 0. This is one gradient step of size η on the policy loss −Σₐ πₐ log P(a), whose
derivative in θₐ is P(a) − πₐ. Write P′ for the new priors.

**Step 1: a search that picks one child lowers every other prior.** Suppose the search picks only a child m, and
P(m) ≥ P(c) for every child c. Then P′(c) ≤ exp(−η P(c)) P(c) for every c ≠ m.

*Proof.* Here π_m = 1 and π_c = 0 for c ≠ m, so θ′_c = θ_c − η P(c). With Z = Σₐ exp(θₐ) and Z′ = Σₐ exp(θ′ₐ),

  P′(c) = exp(θ_c − η P(c)) / Z′ = exp(−η P(c)) P(c) · Z/Z′.

By Jensen's inequality for the exponential, and since Σₐ P(a)² ≤ P(m) Σₐ P(a) = P(m),

  Z′/Z = Σₐ P(a) exp(η(πₐ − P(a))) ≥ exp(η Σₐ P(a)(πₐ − P(a))) = exp(η (P(m) − Σₐ P(a)²)) ≥ 1.

So P′(c) ≤ exp(−η P(c)) P(c). ∎

**Step 2: the loop.** Let q > 0, and let m ≠ w be a child such that (i) P(m) > P(a) for every a ≠ m; (ii)
P(a) < q/(C√N) for every a ≠ m; (iii) Qₜ(m) ≥ q at every simulation after the one that first picks m. Then the search
picks only m, and P′ again satisfies (i) and (ii).

*Proof.* At simulation 1 every child is unpicked and U₁(a) = C P(a), so by (i) the search picks m. Suppose simulations
1 to t − 1 picked only m, where 2 ≤ t ≤ N. Then every a ≠ m is still unpicked, and by (ii), t ≤ N and (iii),

  Uₜ(a) = C P(a) √t < q √(t/N) ≤ q ≤ Qₜ(m) < Uₜ(m).

So simulation t picks m as well, and by induction the search picks only m. Step 1 applies by (i) and gives
P′(a) < P(a) < q/(C√N) for every a ≠ m, which is (ii). Also θ′_m − θ′ₐ = θ_m − θₐ + η(1 − P(m) + P(a)) > θ_m − θₐ > 0,
which is (i). ∎

**Conclusion.** If the round is repeated from the new priors with the same N, C, η and q, and (iii) holds in every
round (an assumption about the values the search sees, which the model keeps fixed while the priors change), then by
Step 2 conditions (i) and (ii) hold at the start of every round, so every search picks only m and w is never picked.
Write pₖ for the prior of w after k rounds. By Step 1, pₖ₊₁ ≤ exp(−η pₖ) pₖ < pₖ, so (pₖ) is decreasing and bounded
below by 0 and converges to some L ≥ 0. Letting k → ∞ gives L ≤ exp(−η L) L, which is impossible for L > 0. So L = 0:
the prior of w tends to 0. ∎