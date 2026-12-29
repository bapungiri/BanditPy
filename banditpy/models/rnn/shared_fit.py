"""Shared recurrent dynamics with one readout per subject.

'SharedGRUFit2Arm' fits a single GRU to several subjects' choices, with a separate
linear readout (weights and bias) for each subject. The recurrent dynamics are the
same for every subject, so they can only hold what the subjects share; the readout
absorbs individual differences in side bias, choice determinism and how strongly
each hidden dimension drives choice. This is the 'dynamic stitching' design of
LFADS (Pandarinath et al. 2018, Nat Methods), with subjects in place of sessions.

Inputs are as in 'VanillaRNNFit2Arm': one-hot previous choice and previous reward,
zeros on a segment's first trial; the hidden state resets at each segment start.
The readout gives 'logit = log p(port 1) / p(port 2)' for the trial.

A subject not seen in training gets a readout through 'readout_cv': the GRU is
frozen, and a logistic-regression readout on its hidden states is fit on half of
the subject's segments and scored on the other half (and the reverse), so every
trial is scored exactly once by a readout that did not see it.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import Bandit2Arm
from .pooled_fit import segment_mask


def segment_arrays(task: Bandit2Arm, segment_starts="window"):
    """Per segment: x (T, 3) inputs and t (T,) targets, 1.0 where port 1 was chosen."""
    bounds = np.append(np.flatnonzero(segment_mask(task, segment_starts)), task.n_trials)
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        c, r = np.asarray(task.choices[a:b], int), np.asarray(task.rewards[a:b], float)
        x = np.zeros((b - a, 3), dtype=np.float32)
        x[np.arange(1, b - a), c[:-1] - 1] = 1.0
        x[1:, 2] = r[:-1]
        out.append((x, (c == 1).astype(np.float32)))
    return out


def _pad(segs):
    """(S, T_max, 3) inputs, (S, T_max) targets and (S, T_max) validity mask."""
    t_max = max(len(t) for _, t in segs)
    x = np.zeros((len(segs), t_max, 3), dtype=np.float32)
    y = np.zeros((len(segs), t_max), dtype=np.float32)
    m = np.zeros((len(segs), t_max), dtype=bool)
    for i, (xs, ts) in enumerate(segs):
        x[i, : len(ts)], y[i, : len(ts)], m[i, : len(ts)] = xs, ts, True
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


def _batches(lengths, batch_size, rng):
    """Index batches of similar-length segments (less padding), in random order."""
    order = np.argsort(np.asarray(lengths) + rng.random(len(lengths)))  # sort, ties broken at random
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return batches


class SharedGRUModel(nn.Module):
    """GRU shared across subjects; per-subject linear readout to the choice logit."""

    def __init__(self, n_subjects, hidden_size=48, input_size=3):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.w = nn.Parameter(0.1 * torch.randn(n_subjects, hidden_size) / np.sqrt(hidden_size))
        self.b = nn.Parameter(torch.zeros(n_subjects))

    def hidden(self, x):
        return self.gru(x)[0]

    def forward(self, x, subj):
        h = self.hidden(x)
        return (h * self.w[subj][:, None, :]).sum(-1) + self.b[subj][:, None]


class SharedGRUFit2Arm:
    """One GRU fit to several subjects at once, with a readout per subject.

    Parameters
    ----------
    tasks : list of core.Bandit2Arm
        One task per subject.
    hidden_size : int
    segment_starts : {'window', 'session', 'block'}
        Where the hidden state resets.
    val_frac : float
        Fraction of each subject's segments held out for early stopping.
    seed : int, optional
        Seeds the weight initialisation, the validation split and the batch order.

    Every subject counts equally in the loss, whatever its trial count: a trial of
    subject s has weight 1 / (number of training trials of s).
    """

    def __init__(self, tasks, hidden_size=48, segment_starts="window", val_frac=0.1, seed=None, device="cpu"):
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)
        self.device = torch.device(device)
        self.hidden_size, self.segment_starts, self.n_subjects = hidden_size, segment_starts, len(tasks)
        self.model = SharedGRUModel(len(tasks), hidden_size).to(self.device)
        self.train_segs, self.train_subj, self.val_segs, self.val_subj = [], [], [], []
        for k, task in enumerate(tasks):
            segs = segment_arrays(task, segment_starts)
            n_val = int(round(val_frac * len(segs))) if len(segs) > 1 else 0
            is_val = np.zeros(len(segs), bool)
            is_val[self.rng.choice(len(segs), n_val, replace=False)] = True
            for s, v in zip(segs, is_val):
                (self.val_segs if v else self.train_segs).append(s)
                (self.val_subj if v else self.train_subj).append(k)
        self.train_subj, self.val_subj = np.array(self.train_subj), np.array(self.val_subj)
        n_tr = np.bincount(self.train_subj, weights=[len(t) for _, t in self.train_segs], minlength=len(tasks))
        self._w_subj = torch.tensor(1.0 / np.maximum(n_tr, 1), dtype=torch.float32, device=self.device)
        self.history = dict(train=[], val=[])
        self.best_epoch = None

    # ---------------------------------------------------------------- training
    def _batch_loss(self, idx, segs, subj_arr):
        x, y, m = (t.to(self.device) for t in _pad([segs[i] for i in idx]))
        subj = torch.as_tensor(subj_arr[idx], device=self.device)
        logit = self.model(x, subj)
        nll = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
        w = self._w_subj[subj][:, None] * m
        return (nll * w).sum(), w.sum(), nll, m, subj

    @torch.no_grad()
    def val_nll(self, batch_size=64):
        """Subject-mean NLL per trial on the validation segments."""
        if not len(self.val_segs):
            return np.nan
        self.model.eval()
        tot = torch.zeros(self.n_subjects, device=self.device)
        cnt = torch.zeros(self.n_subjects, device=self.device)
        for idx in _batches([len(t) for _, t in self.val_segs], batch_size, np.random.default_rng(0)):
            _, _, nll, m, subj = self._batch_loss(idx, self.val_segs, self.val_subj)
            tot.index_add_(0, subj, (nll * m).sum(1))
            cnt.index_add_(0, subj, m.sum(1).float())
        ok = cnt > 0
        return float((tot[ok] / cnt[ok]).mean())

    def fit(self, max_epochs=1000, batch_size=32, lr=1e-3, clip=1.0, patience=30, lr_patience=10, lr_factor=0.3,
            lr_min=1e-5, progress_bar=False, log_every=10):
        """Adam on minibatches of whole segments (full backprop through each segment),
        gradient-norm clipping, learning rate cut by 'lr_factor' after 'lr_patience'
        epochs without a validation improvement (down to 'lr_min'), early stopping after
        'patience' such epochs; keeps the best weights. Returns the history dict
        ('train', 'val': subject-weighted NLL per trial; 'lr')."""
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=lr_factor, patience=lr_patience,
                                                           min_lr=lr_min, threshold=1e-5, threshold_mode="abs")
        self.history.setdefault("lr", [])
        best, best_state, bad = np.inf, None, 0
        lengths = [len(t) for _, t in self.train_segs]
        for epoch in range(max_epochs):
            self.model.train()
            num = den = 0.0
            for idx in _batches(lengths, batch_size, self.rng):
                opt.zero_grad()
                s, w, *_ = self._batch_loss(idx, self.train_segs, self.train_subj)
                (s / w).backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                opt.step()
                num, den = num + s.item(), den + w.item()
            v = self.val_nll()
            self.history["train"].append(num / den)
            self.history["val"].append(v)
            self.history["lr"].append(opt.param_groups[0]["lr"])
            sched.step(v)
            if progress_bar and (epoch % log_every == 0):
                print(f"  epoch {epoch:4d}  train {num / den:.4f}  val {v:.4f}  lr {opt.param_groups[0]['lr']:.1e}",
                      flush=True)
            if v < best - 1e-5:
                best, best_state, bad, self.best_epoch = v, copy.deepcopy(self.model.state_dict()), 0, epoch
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        if progress_bar:
            print(f"  stopped at epoch {epoch}, best {self.best_epoch} (val {best:.4f})", flush=True)
        self.model.eval()
        return self.history

    # ---------------------------------------------------------------- new subjects
    @torch.no_grad()
    def hidden_states(self, task: Bandit2Arm, batch_size=64):
        """Per segment of 'task': (hidden (T, H) array, targets (T,))."""
        self.model.eval()
        segs = segment_arrays(task, self.segment_starts)
        out = [None] * len(segs)
        for idx in _batches([len(t) for _, t in segs], batch_size, np.random.default_rng(0)):
            x, y, m = _pad([segs[i] for i in idx])
            h = self.model.hidden(x.to(self.device)).cpu().numpy()
            for j, i in enumerate(idx):
                n = len(segs[i][1])
                out[i] = (h[j, :n], segs[i][1])
        return out

    def readout_cv(self, task: Bandit2Arm, l2=1e-4, n_folds=2):
        """Score the frozen GRU on a new subject: a logistic-regression readout on its
        hidden states, fit on all segments but one fold (folds interleave segments:
        0, 1, 0, 1, ...) and scored on that fold. Returns NLL per trial and accuracy
        over all trials, each scored by a readout that did not see it."""
        hs = self.hidden_states(task)
        fold = np.arange(len(hs)) % n_folds
        nll_sum, n_correct, n = 0.0, 0, 0
        for f in range(n_folds):
            tr = [hs[i] for i in np.flatnonzero(fold != f)]
            te = [hs[i] for i in np.flatnonzero(fold == f)]
            w, b = fit_logistic(np.concatenate([h for h, _ in tr]), np.concatenate([t for _, t in tr]), l2)
            H, T = np.concatenate([h for h, _ in te]), np.concatenate([t for _, t in te])
            z = H @ w + b
            nll_sum += float(np.sum(np.logaddexp(0, -z) * T + np.logaddexp(0, z) * (1 - T)))
            n_correct += int(np.sum((z > 0) == (T > 0.5)))
            n += len(T)
        return dict(n_trials=n, nll_per_trial=nll_sum / n, accuracy=n_correct / n)

    # ---------------------------------------------------------------- io
    def save(self, path, extra=None):
        torch.save(dict(model_state_dict=self.model.state_dict(), hidden_size=self.hidden_size,
                        n_subjects=self.n_subjects, segment_starts=self.segment_starts,
                        history=self.history, best_epoch=self.best_epoch, extra=extra or {}), path)

    @staticmethod
    def load_model(path, device="cpu"):
        """Return (SharedGRUModel, checkpoint dict) from a saved fit."""
        ck = torch.load(path, map_location=device, weights_only=False)
        model = SharedGRUModel(ck["n_subjects"], ck["hidden_size"])
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        return model, ck


def fit_logistic(H, t, l2=1e-4):
    """Weights and bias of an L2-penalised logistic regression (penalty on weights only),
    by L-BFGS in torch. 'l2' multiplies the mean loss's squared-weight penalty."""
    X = torch.as_tensor(H, dtype=torch.float64)
    y = torch.as_tensor(t, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ w + b, y) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach())
