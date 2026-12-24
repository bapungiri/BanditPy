"""Fit one RNN to several subjects' choices: a shared (pooled) strategy.

'VanillaRNNFit2Arm' fits one network per subject. 'PooledRNNFit2Arm' fits a single
'VanillaRNNModel' to a list of tasks, one per subject, with every subject weighted
equally in the loss whatever its trial count. The network gets no information about
which subject it is predicting, so it can only learn what the subjects share.

Inputs and targets are built exactly as in 'VanillaRNNFit2Arm' (one-hot previous
choice and previous reward, zeros on a segment's first trial), so a pooled network
can be handed to the single-subject tools with 'to_single_fit'.
"""

import numpy as np
import torch
import torch.nn.functional as F

from ...core import Bandit2Arm
from .rnn_fit import VanillaRNNModel, VanillaRNNFit2Arm

PAD = -100  # target value ignored by cross_entropy


def segment_mask(task: Bandit2Arm, segment_starts="window") -> np.ndarray:
    """Boolean array, True where the hidden state resets ('session', 'window', 'block')."""
    ids = {"session": task.session_ids, "window": task.window_ids, "block": task.block_ids}[segment_starts]
    assert ids is not None, f"task has no {segment_starts}_ids"
    return np.concatenate(([True], ids[1:] != ids[:-1]))


def _segment_arrays(task: Bandit2Arm, segment_starts):
    """Per segment: x (T, n_ports + 1) inputs and y (T,) 0-indexed choices."""
    n_ports = task.n_ports
    bounds = np.append(np.flatnonzero(segment_mask(task, segment_starts)), task.n_trials)
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        c, r = task.choices[a:b], task.rewards[a:b]
        x = np.zeros((b - a, n_ports + 1), dtype=np.float32)
        x[np.arange(1, b - a), c[:-1] - 1] = 1.0
        x[1:, n_ports] = r[:-1]
        out.append((x, (c - 1).astype(np.int64)))
    return out


def _pad(segments):
    """Stack segments into (S, T_max, D) inputs and (S, T_max) targets padded with PAD."""
    t_max = max(len(y) for _, y in segments)
    d = segments[0][0].shape[1]
    x = np.zeros((len(segments), t_max, d), dtype=np.float32)
    y = np.full((len(segments), t_max), PAD, dtype=np.int64)
    for i, (xs, ys) in enumerate(segments):
        x[i, : len(ys)] = xs
        y[i, : len(ys)] = ys
    return torch.from_numpy(x), torch.from_numpy(y)


class PooledRNNFit2Arm:
    """One 'VanillaRNNModel' fit to several subjects at once.

    Parameters
    ----------
    tasks : list of core.Bandit2Arm
        One task per subject.
    hidden_size : int
    segment_starts : {'window', 'session', 'block'}
        Where the hidden state resets. 'window' (default) lets the network carry
        information across blocks of a daily window, i.e. see block transitions.
    seed : int, optional
        Seeds the weight initialization.

    The loss is the mean over subjects of each subject's NLL per trial, so every
    subject counts equally. Training is full-batch: all segments of all subjects
    are padded into one tensor and run through the network together.
    """

    def __init__(self, tasks, hidden_size=48, segment_starts="window", seed=None, device="cpu"):
        if seed is not None:
            torch.manual_seed(seed)
        self.device = torch.device(device)
        self.segment_starts = segment_starts
        self.hidden_size = hidden_size
        n_ports = tasks[0].n_ports
        self.model = VanillaRNNModel(n_ports + 1, hidden_size, n_ports).to(self.device)

        segs, subj = [], []
        for k, task in enumerate(tasks):
            s = _segment_arrays(task, segment_starts)
            segs += s
            subj += [k] * len(s)
        self._x, self._y = (t.to(self.device) for t in _pad(segs))
        self._subj = torch.tensor(subj, device=self.device)
        self._n_subj = len(tasks)
        valid = self._y != PAD
        self._n_trials = torch.bincount(self._subj, weights=valid.sum(1).float(), minlength=self._n_subj)
        self.nll_history = []

    def _loss(self):
        logits, _, _ = self.model(self._x)  # (S, T, A)
        nll = F.cross_entropy(logits.transpose(1, 2), self._y, ignore_index=PAD, reduction="none")
        per_subj = torch.zeros(self._n_subj, device=self.device).index_add_(0, self._subj, nll.sum(1))
        return (per_subj / self._n_trials).mean()

    def fit(self, n_epochs=500, lr=1e-3, lr_min=1e-5, progress_bar=False, log_every=50):
        """Adam with cosine learning-rate decay, full batch. Returns the loss history."""
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr_min)
        self.model.train()
        for epoch in range(n_epochs):
            opt.zero_grad()
            loss = self._loss()
            loss.backward()
            opt.step()
            sched.step()
            self.nll_history.append(loss.item())
            if progress_bar and (epoch % log_every == 0 or epoch == n_epochs - 1):
                print(f"  epoch {epoch:4d}  subject-mean NLL/trial {loss.item():.4f}", flush=True)
        self.model.eval()
        return self.nll_history

    @torch.no_grad()
    def evaluate(self, task: Bandit2Arm, batch_size=64) -> dict:
        """NLL per trial and choice accuracy of the network on one task (any subject)."""
        self.model.eval()
        segs = sorted(_segment_arrays(task, self.segment_starts), key=lambda s: len(s[1]))
        nll_sum, n_correct, n = 0.0, 0, 0
        for i in range(0, len(segs), batch_size):
            x, y = (t.to(self.device) for t in _pad(segs[i : i + batch_size]))
            logits, _, _ = self.model(x)
            valid = y != PAD
            nll_sum += F.cross_entropy(logits.transpose(1, 2), y, ignore_index=PAD, reduction="sum").item()
            n_correct += (logits.argmax(-1)[valid] == y[valid]).sum().item()
            n += valid.sum().item()
        return dict(n_trials=n, n_segments=len(segs), nll_per_trial=nll_sum / n, accuracy=n_correct / n)

    def save(self, path, extra=None):
        torch.save(dict(model_state_dict=self.model.state_dict(), hidden_size=self.hidden_size,
                        input_size=self.model.input_size, num_actions=self.model.num_actions,
                        segment_starts=self.segment_starts, nll_history=self.nll_history,
                        extra=extra or {}), path)

    @staticmethod
    def load_model(path, device="cpu"):
        """Return (VanillaRNNModel, checkpoint dict) from a saved pooled fit."""
        ck = torch.load(path, map_location=device, weights_only=False)
        model = VanillaRNNModel(ck["input_size"], ck["hidden_size"], ck["num_actions"])
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        return model, ck

    def to_single_fit(self, task: Bandit2Arm) -> VanillaRNNFit2Arm:
        """A 'VanillaRNNFit2Arm' on 'task' carrying this network's weights, for its
        analyses (predict_proba, compute_logit_dynamics, simulate, ...)."""
        fit = VanillaRNNFit2Arm(task, hidden_size=self.hidden_size, segment_starts=self.segment_starts,
                                device=str(self.device))
        fit.model.load_state_dict(self.model.state_dict())
        fit.model.eval()
        return fit
