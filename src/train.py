"""Self-play training on Chomp with the paper's MCTS and network: vanilla AlphaZero, AZAL and A0GB.

The loop mirrors the authors' AlphaZeroParallel (Chomp-Vanilla/src/alphazero.py and Chomp-Auxiliary/src/
alphazero.py): the same calls to the random number generators in the same order, so that with the same seed and
settings the vanilla arm reproduces their checkpoints exactly (checked by scripts/check_driver.sh). Changes:
- variant "azal": the auxiliary policy loss of their Chomp-Auxiliary code (lambda = 1, smoothing 1e-3), with the
  oracle's best moves read from our exact solution instead of their grundy.cpp (the two agree on every position);
- variant "a0gb": the value target of every stored position is the greedy backup of its own search tree
  (Willemsen, Baier and Kaisers 2021) instead of the game outcome; everything else as vanilla;
- option --first-play parent: in the search, an untried move gets the parent position's current value instead of
  counting as a loss (the fourth arm is vanilla with this option);
- logging only: for every stored position, its oracle data and what the search did (see LOG_FIELDS).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import (Oracle, child_q, greedy_backup, install_first_play_rule,  # noqa: E402
                    install_first_visit_recorder, load_paper_modules)

LOG_FIELDS = [
    "it", "game", "ply", "pos", "z", "y_gb", "v_net", "pw_net", "pw_root", "p_top_other_net",
    "T_w", "q_at_T", "n_w", "n_top", "top_is_win", "action", "action_is_win", "q_other_end", "q_w_end",
    "n_visited",
]


def seed_everything(seed):
    # as experiment_utils/runtime.py of the release
    import os
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class SPG:
    def __init__(self, game):
        self.state = game.get_initial_state()
        self.memory = []
        self.root = None
        self.node = None


class Trainer:
    def __init__(self, a, oracle, modules):
        chomp_mod, mcts_mod, resnet_mod = modules
        self.a = a
        self.oracle = oracle
        self.game = chomp_mod.Chomp(a.rows, a.cols)
        self.device = torch.device("cpu")
        self.model = resnet_mod.ResNet(self.game, a.blocks, a.hidden, self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        self.args = {
            "C": a.C, "num_searches": a.searches, "num_iterations": a.iterations,
            "num_selfPlay_iterations": a.games, "num_parallel_games": a.parallel, "num_epochs": a.epochs,
            "batch_size": a.batch, "temperature": a.temperature, "dirichlet_epsilon": a.dir_eps,
            "dirichlet_alpha": a.dir_alpha, "log_freq": 100,
        }
        self.mcts = mcts_mod.MCTSParallel(self.game, self.args, self.model)
        self.log_rows = []
        self.game_counter = 0
        self.it = 0
        self.loss_log = []

    # ---------- logging helpers (no random numbers are drawn here) ----------
    @torch.no_grad()
    def net_outputs(self, states):
        x = torch.tensor(self.game.get_encoded_state(states), device=self.device)
        logits, value = self.model(x)
        return torch.softmax(logits, axis=1).cpu().numpy(), value.cpu().numpy().reshape(-1)

    def search_record(self, spg, pos, p_net_row, v_net):
        o = self.oracle
        win = set(o.winning_actions(pos))
        valid = self.game.get_valid_moves(spg.root.state).astype(np.float64)
        p = p_net_row.astype(np.float64) * valid
        p = p / p.sum()
        pw_net = float(sum(p[x] for x in win)) if win else np.nan
        others = [x for x in range(len(p)) if valid[x] and x not in win]
        p_top_other = float(max(p[x] for x in others)) if others else np.nan
        kids = spg.root.children
        pw_root = float(sum(c.prior for c in kids if c.action_taken in win)) if win else np.nan
        first = spg.root.__dict__.get("_first", {})
        T_w, q_at_T = -1, np.nan
        if win:
            hits = [(first[x][0], first[x][1]) for x in win if x in first]  # (N, best Q before); f not logged
            if hits:
                hits.sort(key=lambda t: t[0])
                T_w = hits[0][0]
                q_at_T = np.nan if hits[0][1] is None else hits[0][1]
        counts = np.array([c.visit_count for c in kids])
        j = int(np.argmax(counts))
        n_w = int(sum(c.visit_count for c in kids if c.action_taken in win))
        q_other = [child_q(c) for c in kids if c.visit_count > 0 and c.action_taken not in win]
        q_w = [child_q(c) for c in kids if c.visit_count > 0 and c.action_taken in win]
        return {
            "pos": pos, "v_net": float(v_net), "pw_net": pw_net, "pw_root": pw_root,
            "p_top_other_net": p_top_other, "T_w": T_w, "q_at_T": q_at_T, "n_w": n_w,
            "n_top": int(counts[j]), "top_is_win": int(kids[j].action_taken in win),
            "q_other_end": max(q_other) if q_other else np.nan, "q_w_end": max(q_w) if q_w else np.nan,
            "n_visited": int((counts > 0).sum()), "y_gb": float(greedy_backup(spg.root)),
        }

    # ---------- the authors' loop ----------
    def selfPlay(self):
        return_memory = []
        player = 1
        spGames = [SPG(self.game) for _ in range(self.args["num_parallel_games"])]
        game_ids = list(range(self.game_counter, self.game_counter + len(spGames)))
        self.game_counter += len(spGames)
        plies = [0] * len(spGames)
        while len(spGames) > 0:
            states = np.stack([spg.state for spg in spGames])
            p_net, v_net = self.net_outputs(states)  # logging only
            self.mcts.search(states, spGames)
            for i in range(len(spGames))[::-1]:
                spg = spGames[i]
                action_probs = np.zeros(self.game.action_size)
                for child in spg.root.children:
                    action_probs[child.action_taken] = child.visit_count
                action_probs /= np.sum(action_probs)

                pos = self.oracle.index_of_board(spg.root.state)
                rec = self.search_record(spg, pos, p_net[i], v_net[i])
                spg.memory.append((spg.root.state, action_probs, player, rec))

                temperature_action_probs = action_probs ** (1 / self.args["temperature"])
                temperature_action_probs /= temperature_action_probs.sum()
                action = np.random.choice(self.game.action_size, p=temperature_action_probs)
                rec["action"] = int(action)
                rec["action_is_win"] = int(action in set(self.oracle.winning_actions(pos)))
                rec["ply"] = plies[i]
                rec["game"] = game_ids[i]
                plies[i] += 1

                spg.state = self.game.get_next_state(spg.state, action)
                value, is_terminal = self.game.get_value_and_terminated(spg.state, action)

                if is_terminal:
                    for hist_neutral_state, hist_action_probs, hist_player, hist_rec in spg.memory:
                        hist_outcome = value if hist_player == player else self.game.get_opponent_value(value)
                        hist_rec["z"] = int(hist_outcome)
                        hist_rec["it"] = self.it
                        self.log_rows.append(hist_rec)
                        target = hist_rec["y_gb"] if self.a.variant == "a0gb" else hist_outcome
                        return_memory.append((
                            self.game.get_encoded_state(hist_neutral_state),
                            hist_action_probs,
                            target,
                            hist_rec["pos"],
                        ))
                    del spGames[i]
                    del game_ids[i]
                    del plies[i]
            player = self.game.get_opponent(player)
        return return_memory

    def aux_targets(self, positions):
        """AZAL targets as in Chomp-Auxiliary/src/alphazero.py: q(a|s) prop. to (1[a best] + eps) on legal a,
        over states with at least one best move (Grundy value non-zero); mask 0 elsewhere."""
        A = self.game.action_size
        q = np.zeros((len(positions), A), dtype=np.float32)
        mask = np.zeros(len(positions), dtype=np.float32)
        for i, pos in enumerate(positions):
            best = self.oracle.winning_actions(pos)
            if not best:
                continue
            z = np.zeros(A, dtype=np.float32)
            z[best] = 1.0
            valid = np.zeros(A, dtype=np.float32)
            valid[self.oracle.legal_actions(pos)] = 1.0
            t = (z + self.a.aux_eps) * valid
            q[i] = t / float(t.sum())
            mask[i] = 1.0
        return q, mask

    def train(self, memory):
        random.shuffle(memory)
        sums = {"policy": 0.0, "value": 0.0, "aux": 0.0, "n": 0}
        for batchIdx in range(0, len(memory), self.args["batch_size"]):
            sample = memory[batchIdx: batchIdx + self.args["batch_size"]]
            state, policy_targets, value_targets, positions = zip(*sample)
            state, policy_targets, value_targets = (
                np.array(state), np.array(policy_targets), np.array(value_targets).reshape(-1, 1))
            state = torch.tensor(state, dtype=torch.float32, device=self.device)
            policy_targets = torch.tensor(policy_targets, dtype=torch.float32, device=self.device)
            value_targets = torch.tensor(value_targets, dtype=torch.float32, device=self.device)

            out_policy, out_value = self.model(state)
            policy_loss = F.cross_entropy(out_policy, policy_targets)
            value_loss = F.mse_loss(out_value, value_targets)
            loss = policy_loss + value_loss
            aux = torch.tensor(0.0)
            if self.a.variant == "azal":
                q_np, m_np = self.aux_targets(positions)
                q_t = torch.tensor(q_np, dtype=torch.float32, device=self.device)
                m_t = torch.tensor(m_np, dtype=torch.float32, device=self.device)
                log_probs = F.log_softmax(out_policy, dim=1)
                per_sample = -(q_t * log_probs).sum(dim=1)
                aux = (per_sample * m_t).sum() / (m_t.sum() + 1e-8)
                loss = loss + self.a.aux_lambda * aux

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            sums["policy"] += policy_loss.item()
            sums["value"] += value_loss.item()
            sums["aux"] += float(aux.item())
            sums["n"] += 1
        return sums

    def resume(self, out):
        """Continue after the last finished iteration (spot nodes can be reclaimed). state_<it>.pt is written
        last in an iteration, so its presence means everything of that iteration is on disk."""
        for it in range(self.args["num_iterations"] - 1, -1, -1):
            p = out / f"state_{it}.pt"
            if p.exists():
                self.model.load_state_dict(torch.load(out / f"model_{it}.pt"))
                self.optimizer.load_state_dict(torch.load(out / f"optimizer_{it}.pt"))
                st = torch.load(p, weights_only=False)
                np.random.set_state(st["np"])
                random.setstate(st["py"])
                torch.set_rng_state(st["torch"])
                self.game_counter = st["game_counter"]
                return it + 1
        return 0

    def learn(self, out):
        start = self.resume(out)
        if start:
            print(json.dumps({"resumed_at_iteration": start}), flush=True)
        for iteration in range(start, self.args["num_iterations"]):
            self.it = iteration
            t0 = time.time()
            memory = []
            self.model.eval()
            for _ in range(self.args["num_selfPlay_iterations"] // self.args["num_parallel_games"]):
                memory += self.selfPlay()
            t1 = time.time()
            self.model.train()
            epoch_sums = []
            for _ in range(self.args["num_epochs"]):
                epoch_sums.append(self.train(memory))
            t2 = time.time()
            torch.save(self.model.state_dict(), out / f"model_{iteration}.pt")
            torch.save(self.optimizer.state_dict(), out / f"optimizer_{iteration}.pt")
            rows = [r for r in self.log_rows if r["it"] == iteration]
            np.savez_compressed(out / f"selfplay_{iteration}.npz",
                                **{k: np.array([r[k] for r in rows]) for k in LOG_FIELDS})
            self.log_rows = [r for r in self.log_rows if r["it"] != iteration]
            last = epoch_sums[-1]
            info = {
                "iteration": iteration, "positions": len(memory), "selfplay_s": round(t1 - t0, 1),
                "train_s": round(t2 - t1, 1),
                "loss_last_epoch": {k: last[k] / max(last["n"], 1) for k in ("policy", "value", "aux")},
                "loss_first_epoch": {k: epoch_sums[0][k] / max(epoch_sums[0]["n"], 1)
                                     for k in ("policy", "value", "aux")},
            }
            with open(out / "progress.jsonl", "a") as f:
                f.write(json.dumps(info) + "\n")
            tmp = out / f"state_{iteration}.tmp"
            torch.save({"np": np.random.get_state(), "py": random.getstate(), "torch": torch.get_rng_state(),
                        "game_counter": self.game_counter}, tmp)
            tmp.rename(out / f"state_{iteration}.pt")
            print(json.dumps(info), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-src", required=True, help="the release's Chomp-Vanilla/src directory")
    ap.add_argument("--oracle", required=True, help="npz from src/chomp_exact.py for the same board")
    ap.add_argument("--variant", choices=["vanilla", "azal", "a0gb"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=9)
    ap.add_argument("--cols", type=int, default=10)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--searches", type=int, default=200)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--games", type=int, default=700)
    ap.add_argument("--parallel", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--weight-decay", type=float, default=0.0001)
    ap.add_argument("--C", type=float, default=2.0)
    ap.add_argument("--temperature", type=float, default=1.25)
    ap.add_argument("--dir-eps", type=float, default=0.25)
    ap.add_argument("--dir-alpha", type=float, default=0.3)
    ap.add_argument("--aux-lambda", type=float, default=1.0)
    ap.add_argument("--aux-eps", type=float, default=1e-3)
    ap.add_argument("--first-play", choices=["loss", "parent", "draw"], default="loss",
                    help="value of an untried move in the search: the paper's 'loss', or the parent's value")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(vars(a), f, indent=2)
    oracle = Oracle(a.oracle)
    assert (oracle.H, oracle.W) == (a.rows, a.cols)
    modules = load_paper_modules(a.paper_src)
    install_first_visit_recorder(modules[1])
    install_first_play_rule(modules[1], a.first_play)
    seed_everything(a.seed)
    trainer = Trainer(a, oracle, modules)
    trainer.learn(out)


if __name__ == "__main__":
    main()
