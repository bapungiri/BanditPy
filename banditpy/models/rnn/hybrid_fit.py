"""Hybrid neural-cognitive models for 2-arm bandits, after Eckstein et al. (2025).

The choice logit is the sum of a reward module (values Q, scaled by beta) and an action
module (habit C, scaled by a weight w), plus a port bias. The reward module never sees
which port a value belongs to beyond 'chosen' / 'unchosen'; the action module never sees
reward. Each module is one of

    'q'    Qlearn as 'banditpy.models.policy.Qlearn' (alpha_c, alpha_u; choice trace with
           alpha_h and sticky), every parameter per subject. Reproduces the fitted policy.
    'mlp'  a small MLP gives each port's update from the current values:
           reward module  dQ_a = f(Q_a, Q_other, r, chosen_a)
           action module  dC_a = g(C_a, C_other, chosen_a)
    'rnn'  each port keeps a hidden state updated by a GRU cell, read out linearly:
           reward module  h_a <- GRU([r, chosen_a, Q_other], h_a),  Q_a = lin(h_a)
           action module  k_a <- GRU([chosen_a, C_other], k_a),     C_a = lin(k_a)

The networks are shared by every subject of a fit; per subject are only beta, w and bias
(for 'q' modules also their own alphas and sticky). Both ports use the same update rule,
so any port preference sits in the bias. Logit of choosing port 1 (index 0):

    'q' modules:  beta * (Q_0 - Q_1 + 2 bias) - 2 sticky (h - 0.5)    (as Qlearn)
    networks:     beta * (Q_0 - Q_1) + w * (C_0 - C_1) + bias

States reset at the start of every segment (block window by default).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import Bandit2Arm
from .pooled_fit import segment_mask

__all__ = ["HybridModel", "HybridFit2Arm", "hybrid_segments"]

# per-subject parameter bounds ('q' modules); networks' subject parameters are unbounded
# except beta (softplus, > 0)
Q_BOUNDS = dict(alpha_c=(0.0, 0.99), alpha_u=(-0.99, 0.99), alpha_h=(0.0, 1.0), beta=(1.0, 10.0),
                sticky=(0.0, 20.0), bias=(-1.0, 1.0))


def hybrid_segments(task: Bandit2Arm, segment_starts="window"):
    """Per segment: (port index 0/1 per trial, reward per trial)."""
    bounds = np.append(np.flatnonzero(segment_mask(task, segment_starts)), task.n_trials)
    c, r = np.asarray(task.choices, int) - 1, np.asarray(task.rewards, float)
    return [(c[a:b], r[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]


def _pad(segs):
    t_max = max(len(c) for c, _ in segs)
    C = np.zeros((len(segs), t_max), dtype=np.int64)
    R = np.zeros((len(segs), t_max), dtype=np.float32)
    M = np.zeros((len(segs), t_max), dtype=bool)
    for i, (c, r) in enumerate(segs):
        C[i, : len(c)], R[i, : len(c)], M[i, : len(c)] = c, r, True
    return torch.from_numpy(C), torch.from_numpy(R), torch.from_numpy(M)


def _batches(lengths, batch_size, rng):
    order = np.argsort(np.asarray(lengths) + rng.random(len(lengths)))
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return batches


def _mlp(n_in, hidden, n_out=1):
    net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                        nn.Linear(hidden, n_out))
    nn.init.zeros_(net[-1].weight), nn.init.zeros_(net[-1].bias)  # start as 'no update'
    return net


class HybridModel(nn.Module):
    """See the module docstring. 'forward(C, R, subj)' returns the logit of choosing port 1
    before each trial, (S, T)."""

    def __init__(self, n_subjects, reward="mlp", action="mlp", hidden_size=16):
        super().__init__()
        assert reward in ("q", "mlp", "rnn") and action in ("q", "mlp", "rnn")
        self.reward, self.action, self.hidden_size, self.n_subjects = reward, action, hidden_size, n_subjects
        H = hidden_size
        if reward == "mlp":
            self.f_r = _mlp(4, H)
        elif reward == "rnn":
            self.cell_r, self.out_r = nn.GRUCell(3, H), nn.Linear(H, 1)
        if action == "mlp":
            self.f_a = _mlp(3, H)
        elif action == "rnn":
            self.cell_a, self.out_a = nn.GRUCell(2, H), nn.Linear(H, 1)
        # per-subject parameters, unconstrained
        names = []
        if reward == "q":
            names += ["alpha_c", "alpha_u"]
        if action == "q":
            names += ["alpha_h", "sticky"]
        else:
            names += ["w"]
        names += ["beta", "bias"]
        self.subject_names = names
        self.raw = nn.ParameterDict({n: nn.Parameter(torch.zeros(n_subjects)) for n in names})
        with torch.no_grad():
            if "w" in self.raw:
                self.raw["w"].fill_(1.0)
            if reward != "q":
                self.raw["beta"].fill_(float(np.log(np.expm1(3.0))))  # softplus -> 3

    # ------------------------------------------------------------ subject parameters
    def _bounded(self, name):
        return name in Q_BOUNDS and (name != "beta" or self.reward == "q") and (
            name != "bias" or self.reward == "q")

    def subject_params(self, subj=None):
        """Dict of constrained per-subject parameters (tensors), all subjects or 'subj'."""
        out = {}
        for n, p in self.raw.items():
            v = p if subj is None else p[subj]
            if self._bounded(n):
                lo, hi = Q_BOUNDS[n]
                out[n] = lo + (hi - lo) * torch.sigmoid(v)
            elif n == "beta":
                out[n] = F.softplus(v)
            else:
                out[n] = v
        return out

    def set_subject_params(self, values, subj):
        """Set constrained values (dict name -> float) for subject index 'subj'."""
        with torch.no_grad():
            for n, v in values.items():
                if self._bounded(n):
                    lo, hi = Q_BOUNDS[n]
                    u = np.clip((v - lo) / (hi - lo), 1e-6, 1 - 1e-6)
                    self.raw[n][subj] = float(np.log(u / (1 - u)))
                elif n == "beta":
                    self.raw[n][subj] = float(np.log(np.expm1(max(v, 1e-6))))
                else:
                    self.raw[n][subj] = float(v)

    def module_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("raw.")]

    # ------------------------------------------------------------ dynamics
    def forward(self, C, R, subj, return_states=False):
        S, T = C.shape
        sp = self.subject_params(subj)
        dev = C.device
        rows = torch.arange(S, device=dev)
        # reward module state
        if self.reward == "rnn":
            hr = torch.zeros(S, 2, self.hidden_size, device=dev)
            Q = self.out_r(hr).squeeze(-1)
        else:
            Q = torch.full((S, 2), 0.5, device=dev)
        if self.action == "q":
            h = torch.full((S,), 0.5, device=dev)
        elif self.action == "rnn":
            ha = torch.zeros(S, 2, self.hidden_size, device=dev)
            Cv = self.out_a(ha).squeeze(-1)
        else:
            Cv = torch.zeros(S, 2, device=dev)
        logits, states = [], []
        for t in range(T):
            if self.reward == "q":
                z = sp["beta"] * (Q[:, 0] - Q[:, 1] + 2 * sp["bias"])
            else:
                z = sp["beta"] * (Q[:, 0] - Q[:, 1]) + sp["bias"]
            if self.action == "q":
                z = z - 2 * sp["sticky"] * (h - 0.5)
            else:
                z = z + sp["w"] * (Cv[:, 0] - Cv[:, 1])
            logits.append(z)
            if return_states:
                states.append(torch.cat([Q, (h[:, None] if self.action == "q" else Cv)], 1))
            c, r = C[:, t], R[:, t]
            chosen = F.one_hot(c, 2).float()  # (S, 2)
            # ---- reward module
            if self.reward == "q":
                qc = Q[rows, c]
                pe = r - qc
                new_c = (qc + sp["alpha_c"] * pe).clamp(0.0, 1.0)
                new_u = (Q[rows, 1 - c] + sp["alpha_u"] * pe).clamp(0.0, 1.0)
                Q = torch.where(chosen.bool(), new_c[:, None], new_u[:, None])
            elif self.reward == "mlp":
                inp = torch.stack([Q, Q.flip(1), r[:, None].expand(S, 2), chosen], -1)
                Q = Q + self.f_r(inp).squeeze(-1)
            else:
                inp = torch.stack([r[:, None].expand(S, 2), chosen, Q.flip(1)], -1)
                hr = self.cell_r(inp.reshape(2 * S, 3), hr.reshape(2 * S, -1)).reshape(S, 2, -1)
                Q = self.out_r(hr).squeeze(-1)
            # ---- action module
            if self.action == "q":
                h = h + sp["alpha_h"] * (c.float() - h)
            elif self.action == "mlp":
                inp = torch.stack([Cv, Cv.flip(1), chosen], -1)
                Cv = Cv + self.f_a(inp).squeeze(-1)
            else:
                inp = torch.stack([chosen, Cv.flip(1)], -1)
                ha = self.cell_a(inp.reshape(2 * S, 2), ha.reshape(2 * S, -1)).reshape(S, 2, -1)
                Cv = self.out_a(ha).squeeze(-1)
        L = torch.stack(logits, 1)
        return (L, torch.stack(states, 1)) if return_states else L


class HybridFit2Arm:
    """Fit a 'HybridModel' to several subjects at once (shared modules, per-subject
    parameters), then score new subjects with the modules frozen.

    Parameters
    ----------
    tasks : list of core.Bandit2Arm, one per subject (may be empty for 'q'/'q' models,
        which have no shared part)
    reward, action : {'q', 'mlp', 'rnn'}
    hidden_size : int
    val_frac : float, fraction of each subject's segments held out for early stopping
    seed : int, optional

    Every subject counts equally in the loss: a trial of subject s has weight
    1 / (training trials of s).
    """

    def __init__(self, tasks, reward="mlp", action="mlp", hidden_size=16, segment_starts="window",
                 val_frac=0.1, seed=None, device="cpu"):
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)
        self.device = torch.device(device)
        self.kw = dict(reward=reward, action=action, hidden_size=hidden_size)
        self.segment_starts = segment_starts
        self.model = HybridModel(max(len(tasks), 1), **self.kw).to(self.device)
        self.train_segs, self.train_subj, self.val_segs, self.val_subj = [], [], [], []
        for k, task in enumerate(tasks):
            segs = hybrid_segments(task, segment_starts)
            n_val = int(round(val_frac * len(segs))) if len(segs) > 1 else 0
            is_val = np.zeros(len(segs), bool)
            is_val[self.rng.choice(len(segs), n_val, replace=False)] = True
            for s, v in zip(segs, is_val):
                (self.val_segs if v else self.train_segs).append(s)
                (self.val_subj if v else self.train_subj).append(k)
        self.train_subj, self.val_subj = np.array(self.train_subj, int), np.array(self.val_subj, int)
        n_tr = np.bincount(self.train_subj, weights=[len(c) for c, _ in self.train_segs], minlength=len(tasks))
        self._w_subj = torch.tensor(1.0 / np.maximum(n_tr, 1), dtype=torch.float32, device=self.device)
        self.history = dict(train=[], val=[], lr=[])
        self.best_epoch = None

    # ---------------------------------------------------------------- training
    def _loss(self, idx, segs, subj_arr):
        C, R, M = (t.to(self.device) for t in _pad([segs[i] for i in idx]))
        subj = torch.as_tensor(subj_arr[idx], device=self.device)
        z = self.model(C, R, subj)
        y = (C == 0).float()
        nll = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        return nll, M, subj

    @torch.no_grad()
    def val_nll(self, batch_size=256):
        if not len(self.val_segs):
            return np.nan
        tot = torch.zeros(self.model.n_subjects)
        cnt = torch.zeros(self.model.n_subjects)
        for idx in _batches([len(c) for c, _ in self.val_segs], batch_size, np.random.default_rng(0)):
            nll, M, subj = self._loss(idx, self.val_segs, self.val_subj)
            tot.index_add_(0, subj.cpu(), (nll * M).sum(1).cpu())
            cnt.index_add_(0, subj.cpu(), M.sum(1).float().cpu())
        ok = cnt > 0
        return float((tot[ok] / cnt[ok]).mean())

    def fit(self, max_epochs=1000, batch_size=64, lr=3e-3, clip=1.0, patience=30, lr_patience=10,
            lr_factor=0.3, lr_min=1e-5, log_every=5):
        """Adam on modules and per-subject parameters together; learning rate cut on
        validation plateaus, early stopping, best weights kept."""
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=lr_factor, patience=lr_patience,
                                                           min_lr=lr_min, threshold=1e-5, threshold_mode="abs")
        best, bad, best_state = np.inf, 0, None
        lengths = [len(c) for c, _ in self.train_segs]
        for epoch in range(max_epochs):
            num = den = 0.0
            for idx in _batches(lengths, batch_size, self.rng):
                nll, M, subj = self._loss(idx, self.train_segs, self.train_subj)
                w = self._w_subj[subj][:, None] * M
                loss = (nll * w).sum() / w.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                opt.step()
                num += float((nll * w).sum()); den += float(w.sum())
            v = self.val_nll()
            self.history["train"].append(num / den), self.history["val"].append(v)
            self.history["lr"].append(opt.param_groups[0]["lr"])
            sched.step(v)
            if epoch % log_every == 0:
                print(f"  epoch {epoch:4d}  train {num / den:.4f}  val {v:.4f}  lr {opt.param_groups[0]['lr']:.1e}",
                      flush=True)
            if v < best - 1e-5:
                best, bad, self.best_epoch = v, 0, epoch
                best_state = {k: t.detach().clone() for k, t in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        print(f"  stopped at epoch {epoch}, best {self.best_epoch} (val {best:.4f})", flush=True)
        return self.history

    # ---------------------------------------------------------------- new subjects
    def _subject_model(self, init=None):
        """A one-subject copy of the model: modules frozen (shared weights copied), the
        subject parameters free, initialised at 'init' (constrained values) or at the
        median over the training subjects."""
        m = HybridModel(1, **self.kw).to(self.device)
        sd = {k: v for k, v in self.model.state_dict().items() if not k.startswith("raw.")}
        m.load_state_dict(sd, strict=False)
        for p in m.module_parameters():
            p.requires_grad_(False)
        if init is None:
            init = {k: float(v.median()) for k, v in self.model.subject_params().items()}
        m.set_subject_params(init, 0)
        return m

    @staticmethod
    def _nll_sum(m, segs, batch_size=256):
        tot, n = 0.0, 0
        for idx in _batches([len(c) for c, _ in segs], batch_size, np.random.default_rng(0)):
            C, R, M = _pad([segs[i] for i in idx])
            z = m(C, R, torch.zeros(len(idx), dtype=torch.long))
            nll = F.binary_cross_entropy_with_logits(z, (C == 0).float(), reduction="none")
            tot = tot + (nll * M).sum(); n += int(M.sum())
        return tot, n

    def fit_subject(self, segs, n_starts=4, seed=0, max_iter=200):
        """Fit one subject's parameters on 'segs' (modules frozen) with L-BFGS from the
        training-subject median and 'n_starts' - 1 random starts. Returns the best
        one-subject model and its NLL per trial on 'segs'."""
        rng = np.random.default_rng(seed)
        best, best_m = np.inf, None
        for s in range(n_starts):
            init = None
            if s > 0 or self.model.n_subjects == 1 and not len(self.train_segs):
                init = {}
                for n in self.model.subject_names:
                    if n in Q_BOUNDS and self.model._bounded(n):
                        lo, hi = Q_BOUNDS[n]
                        init[n] = float(rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo)))
                    elif n == "beta":
                        init[n] = float(rng.uniform(0.5, 8.0))
                    elif n == "w":
                        init[n] = float(rng.uniform(-1, 3))
                    else:
                        init[n] = float(rng.uniform(-0.5, 0.5))
            m = self._subject_model(init)
            params = list(m.raw.parameters())
            opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, tolerance_grad=1e-7,
                                    tolerance_change=1e-10, history_size=20, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                tot, n = self._nll_sum(m, segs)
                loss = tot / n
                loss.backward()
                return loss

            try:
                opt.step(closure)
            except RuntimeError:
                continue
            with torch.no_grad():
                tot, n = self._nll_sum(m, segs)
            v = float(tot) / n
            if np.isfinite(v) and v < best:
                best, best_m = v, m
        return best_m, best

    @torch.no_grad()
    def score(self, m, segs):
        """NLL summed, accuracy count and trial count of one-subject model 'm' on 'segs'."""
        nll, corr, n = 0.0, 0, 0
        for idx in _batches([len(c) for c, _ in segs], 256, np.random.default_rng(0)):
            C, R, M = _pad([segs[i] for i in idx])
            z = m(C, R, torch.zeros(len(idx), dtype=torch.long))
            y = (C == 0).float()
            nll += float((F.binary_cross_entropy_with_logits(z, y, reduction="none") * M).sum())
            corr += int((((z > 0).float() == y) & M).sum()); n += int(M.sum())
        return nll, corr, n

    def subject_cv(self, task, n_folds=2, n_starts=4, seed=0):
        """Score a subject: its parameters fit on all segments but one fold (segments
        interleaved 0, 1, 0, 1, ...) with the modules frozen, scored on that fold.
        Returns NLL per trial, accuracy, trial count and the per-fold parameters."""
        segs = hybrid_segments(task, self.segment_starts)
        fold = np.arange(len(segs)) % n_folds
        nll, corr, n, params = 0.0, 0, 0, []
        for f in range(n_folds):
            tr = [segs[i] for i in np.flatnonzero(fold != f)]
            te = [segs[i] for i in np.flatnonzero(fold == f)]
            m, _ = self.fit_subject(tr, n_starts=n_starts, seed=seed + f)
            a, b, c = self.score(m, te)
            nll, corr, n = nll + a, corr + b, n + c
            params.append({k: float(v) for k, v in m.subject_params(0).items()})
        return dict(n_trials=n, nll_per_trial=nll / n, accuracy=corr / n, params=params)

    # ---------------------------------------------------------------- io
    def save(self, path, extra=None):
        torch.save(dict(model_state_dict=self.model.state_dict(), kw=self.kw, n_subjects=self.model.n_subjects,
                        segment_starts=self.segment_starts, history=self.history, best_epoch=self.best_epoch,
                        extra=extra or {}), path)

    @staticmethod
    def load_model(path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        m = HybridModel(ck["n_subjects"], **ck["kw"])
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        return m, ck
