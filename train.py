"""Stage 2: a 2-layer graph attention network over the 60 EEG electrodes, on top of the
frozen Universal Brain Model embeddings.

  * 5-fold stratified cross-validation (inner validation split for model selection)
  * attention maps + saliency -> per-class "constellations"
  * electrode dropout: random vs greedy backward elimination, accuracy vs electrode count
  * the best 4-electrode "headband", retrained from scratch and compared with random 4s

Writes web/data/data.json, web/data/head.json, web/data/cortex.json
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GATConv

ROOT = Path(__file__).resolve().parent
CACHE, OUT = ROOT / "cache", ROOT / "web" / "data"
OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["hear_left", "hear_right", "see_left", "see_right"]
K_NEIGHBORS = 4
SEED = 0


def seed_all(s):
    np.random.seed(s)
    torch.manual_seed(s)


# ------------------------------------------------------------------ graph construction
def knn_edges(pos, keep, k=K_NEIGHBORS):
    """Undirected k-nearest-neighbour scalp graph among the kept electrodes, as local
    indices (0..len(keep)-1). Removing electrodes re-wires their neighbours: the arcs
    'reroute' exactly as drawn on the page (same rule in JS)."""
    keep = np.asarray(keep)
    n = len(keep)
    if n < 2:
        return np.zeros((2, 0), np.int64)
    p = pos[keep]
    d = ((p[:, None] - p[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn_idx = np.argsort(d, axis=1)[:, :min(k, n - 1)]
    pairs = {(min(i, j), max(i, j)) for i in range(n) for j in nn_idx[i]}
    return np.array(sorted(pairs), np.int64).T


def directed(e):
    return np.concatenate([e, e[::-1]], axis=1)


# ------------------------------------------------------------------ model
class ConstellationGAT(nn.Module):
    def __init__(self, in_dim, n_nodes=60, hid=64, heads=4, n_cls=4, p_in=0.7, p=0.3,
                 node_readout=True):
        super().__init__()
        # electrode-specific readout: each electrode casts its own learned vote, summed over
        # the electrodes that are switched on (keeps "which electrode said what")
        self.node_w = nn.Parameter(torch.randn(n_nodes, hid, n_cls) * 0.02) if node_readout else None
        self.inp = nn.Sequential(nn.Dropout(p_in), nn.Linear(in_dim, hid), nn.GELU(),
                                 nn.LayerNorm(hid))
        self.pos = nn.Sequential(nn.Linear(3, hid), nn.GELU(), nn.Linear(hid, hid))
        self.g1 = GATConv(hid, hid // heads, heads=heads, dropout=0.2)
        self.g2 = GATConv(hid, hid, heads=1, dropout=0.2)
        self.norm1, self.norm2 = nn.LayerNorm(hid), nn.LayerNorm(hid)
        self.drop = nn.Dropout(p)
        self.head = nn.Sequential(nn.Linear(2 * hid, hid), nn.GELU(), nn.Dropout(p),
                                  nn.Linear(hid, n_cls))

    def forward(self, x, pos, edge_index, ids=None, return_att=False):
        """x (B, n, F) features of the n kept electrodes, pos (n, 3), edge_index (2, E)
        local & directed. The B graphs share one electrode set, so batching is a reshape."""
        B, n, _ = x.shape
        h = self.inp(x) + self.pos(pos)[None]
        h = h.reshape(B * n, -1)
        ei = (edge_index[:, None, :] + (torch.arange(B, device=x.device) * n)[None, :, None])
        ei = ei.reshape(2, -1)
        a, (e1, al1) = self.g1(h, ei, return_attention_weights=True)
        h = self.norm1(h + self.drop(F.elu(a)))
        a, (e2, al2) = self.g2(h, ei, return_attention_weights=True)
        h = self.norm2(h + self.drop(F.elu(a)))
        h = h.reshape(B, n, -1)
        logits = self.head(torch.cat([h.mean(1), h.amax(1)], -1))
        if self.node_w is not None and ids is not None:
            logits = logits + torch.einsum("bnh,nhc->bc", h, self.node_w[ids]) / n ** 0.5
        if return_att:
            return logits, (e1, al1.mean(1)), (e2, al2.mean(1))
        return logits


# ------------------------------------------------------------------ training helpers
class Fold:
    """Everything one outer fold needs: data on the GPU, standardised with train stats."""

    def __init__(self, X, y, pos, tr, va, te):
        mu = X[tr].mean((0, 1), keepdims=True)
        sd = X[tr].std((0, 1), keepdims=True) + 1e-6
        Xs = ((X - mu) / sd).astype(np.float32)
        self.X = torch.tensor(Xs, device=DEV)
        self.y = torch.tensor(y, device=DEV)
        self.pos = torch.tensor(pos, dtype=torch.float32, device=DEV)
        self.pos_np = pos
        self.tr, self.va, self.te = tr, va, te
        self._edges = {}

    def edges(self, keep):
        key = tuple(keep)
        if key not in self._edges:
            self._edges[key] = torch.tensor(directed(knn_edges(self.pos_np, keep)),
                                            device=DEV)
        return self._edges[key]

    @torch.no_grad()
    def logits(self, model, idx, keep):
        model.eval()
        keep = np.asarray(keep)
        return model(self.X[idx][:, keep], self.pos[keep], self.edges(keep), self.ids(keep))

    def ids(self, keep):
        return torch.as_tensor(np.asarray(keep), device=DEV)

    def score(self, model, idx, keep):
        lg = self.logits(model, idx, keep)
        y = self.y[idx]
        return (lg.argmax(1) == y).float().mean().item(), F.cross_entropy(lg, y).item(), lg


def train_model(fold, keep_all, epochs=160, node_drop=True, lr=2e-3, seed=0, arch=None):
    seed_all(seed)
    keep_all = np.asarray(keep_all)
    model = ConstellationGAT(fold.X.shape[-1], n_nodes=fold.X.shape[1], **(arch or {})).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * 4)
    best, best_state = (-1, 1e9), None
    tr = np.array(fold.tr)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        rng.shuffle(tr)
        for b in np.array_split(tr, 4):
            keep = keep_all
            if node_drop and len(keep_all) > 4 and rng.random() < 0.6:
                # electrode-dropout augmentation: one model that works on any headset
                m = rng.integers(2, len(keep_all) + 1)
                keep = np.sort(rng.choice(keep_all, m, replace=False))
            lg = model(fold.X[b][:, keep], fold.pos[keep], fold.edges(keep), fold.ids(keep))
            loss = F.cross_entropy(lg, fold.y[b], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if ep >= epochs // 3:
            acc, nll, _ = fold.score(model, fold.va, keep_all)
            if (acc, -nll) > (best[0], -best[1]):
                best = (acc, nll)
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def saliency(fold, model, idx, keep):
    """|gradient x input| of the true-class logit, per electrode."""
    model.eval()
    keep = np.asarray(keep)
    x = fold.X[idx][:, keep].clone().requires_grad_(True)
    lg = model(x, fold.pos[keep], fold.edges(keep), fold.ids(keep))
    lg.gather(1, fold.y[idx][:, None]).sum().backward()
    return (x.grad * x).abs().sum(-1).detach().cpu().numpy()  # (B, n)


def attention(fold, model, idx, keep, und_edges):
    """Per-trial attention of each undirected edge: both directions, both layers."""
    model.eval()
    keep = np.asarray(keep)
    n = len(keep)
    with torch.no_grad():
        _, (e1, a1), (e2, a2) = model(fold.X[idx][:, keep], fold.pos[keep],
                                      fold.edges(keep), fold.ids(keep), return_att=True)
    B = len(idx)
    lookup = {(i, j): k for k, (i, j) in enumerate(und_edges.T)}
    out = np.zeros((B, und_edges.shape[1]))
    for e, a in ((e1, a1), (e2, a2)):
        e, a = e.cpu().numpy(), a.cpu().numpy()
        g = e[0] // n
        s, t = e[0] % n, e[1] % n
        for gi, si, ti, ai in zip(g, s, t, a):
            k = lookup.get((min(si, ti), max(si, ti)))
            if k is not None and si != ti:
                out[gi, k] += ai
    return out / 4.0  # 2 directions x 2 layers


def greedy_elimination(fold, model, keep_all, crit_idx):
    """Backward elimination: repeatedly drop the electrode whose removal hurts the
    inner-validation log-likelihood least. Returns removal order (first removed first)."""
    keep, order = list(keep_all), []
    while len(keep) > 1:
        best = None
        for c in keep:
            trial = [k for k in keep if k != c]
            acc, nll, _ = fold.score(model, crit_idx, trial)
            key = (nll - 0.5 * acc)
            if best is None or key < best[0]:
                best = (key, c)
        keep.remove(best[1])
        order.append(best[1])
    order.append(keep[0])
    return order


def write_cloud(path, pts):
    """Point cloud as int16-quantised xyz, base64 in JSON (~0.01 mm resolution)."""
    import base64
    lo, hi = pts.min(0), pts.max(0)
    q = np.round((pts - lo) / (hi - lo) * 65535 - 32768).astype("<i2")
    path.write_text(json.dumps({"n": int(len(pts)), "lo": lo.tolist(), "hi": hi.tolist(),
                                "xyz": base64.b64encode(q.tobytes()).decode()}))


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    emb = np.load(CACHE / "embeddings.npz")
    geo = np.load(CACHE / "geometry.npz")
    feats, y = emb["feats"], emb["labels"].astype(np.int64)
    names = [str(c) for c in emb["ch_names"]]
    N, C, P, D = feats.shape
    X = feats.reshape(N, C, P * D)
    elec = geo["elec"]  # head-frame mm, snapped onto the scalp
    pos = (elec - elec.mean(0)) / 100.0  # graph positions (dm), same frame as the page
    full = np.arange(C)
    und_full = knn_edges(pos, full)
    print(f"{N} trials, {C} electrodes, node features {P}x{D}, {und_full.shape[1]} edges")

    # ---- sanity baseline: linear probe on the mean token (the UBM tutorial recipe)
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
    lin = cross_val_score(probe, feats.mean((1, 2)), y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    print(f"linear probe on mean token: {lin.mean():.3f} ± {lin.std():.3f}")

    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    counts = [60, 50, 40, 32, 24, 16, 12, 8, 6, 5, 4, 3, 2, 1]
    counts = [c for c in counts if c <= C]
    if counts[0] != C:
        counts = [C] + counts
    R = {"full": [], "rand": {c: [] for c in counts}, "greedy": {c: [] for c in counts},
         "rand_hv": {c: [] for c in counts}, "greedy_hv": {c: [] for c in counts}}
    att_sum = np.zeros((4, und_full.shape[1]))
    sal_sum = np.zeros((4, C))
    cls_n = np.zeros(4)
    conf = np.zeros((4, 4), int)
    orders = []
    rng = np.random.default_rng(SEED)
    hv = lambda lg, yy: ((lg.argmax(1) >= 2) == (yy >= 2)).float().mean().item()

    for f, (trv, te) in enumerate(skf.split(X, y)):
        tr, va = train_test_split(trv, test_size=0.2, stratify=y[trv], random_state=f)
        fold = Fold(X, y, pos, tr, va, te)
        model = train_model(fold, full, seed=f)
        acc, _, lg = fold.score(model, te, full)
        R["full"].append(acc)
        for t, p in zip(y[te], lg.argmax(1).cpu().numpy()):
            conf[t, p] += 1
        print(f"fold {f}: test acc {acc:.3f}  ({time.time() - t0:.0f}s)")

        # explanations on held-out trials
        A = attention(fold, model, te, full, und_full)
        S = saliency(fold, model, te, full)
        for c in range(4):
            m = y[te] == c
            att_sum[c] += A[m].sum(0)
            sal_sum[c] += S[m].sum(0)
            cls_n[c] += m.sum()

        # random removal
        for n in counts:
            for _ in range(1 if n == C else 25):
                keep = np.sort(rng.choice(C, n, replace=False))
                _, _, lg = fold.score(model, te, keep)
                R["rand"][n].append((lg.argmax(1) == fold.y[te]).float().mean().item())
                R["rand_hv"][n].append(hv(lg, fold.y[te]))

        # greedy removal: chosen on the inner validation split, scored on the test fold
        order = greedy_elimination(fold, model, full, np.concatenate([va]))
        orders.append(order)
        for n in counts:
            keep = np.sort(order[C - n:])
            _, _, lg = fold.score(model, te, keep)
            R["greedy"][n].append((lg.argmax(1) == fold.y[te]).float().mean().item())
            R["greedy_hv"][n].append(hv(lg, fold.y[te]))
        print(f"   greedy@4 {R['greedy'][4][-1]:.3f}  random@4 "
              f"{np.mean(R['rand'][4][-25:]):.3f}  ({time.time() - t0:.0f}s)")

    print(f"GAT 4-way accuracy: {np.mean(R['full']):.3f} ± {np.std(R['full']):.3f}")

    # ---- consensus elimination order (mean survival rank across folds)
    survival = np.zeros(C)
    for o in orders:
        for r, e in enumerate(o):
            survival[e] += r
    consensus = list(np.argsort(survival))  # first removed ... last survivor
    band = sorted(consensus[-4:])
    print("headband:", [names[i] for i in band])

    # ---- the headband, retrained from scratch on only its 4 electrodes, vs random 4s
    def cv_subset(keep, seed):
        accs, hvs = [], []
        for f, (trv, te) in enumerate(StratifiedKFold(5, shuffle=True,
                                                      random_state=SEED + 7).split(X, y)):
            tr, va = train_test_split(trv, test_size=0.2, stratify=y[trv], random_state=f)
            fold = Fold(X, y, pos, tr, va, te)
            m = train_model(fold, keep, epochs=120, node_drop=False, seed=seed + f)
            a, _, lg = fold.score(m, te, keep)
            accs.append(a)
            hvs.append(hv(lg, fold.y[te]))
        return float(np.mean(accs)), float(np.std(accs)), float(np.mean(hvs))

    band_acc = cv_subset(band, 100)
    rand4 = [cv_subset(np.sort(rng.choice(C, 4, replace=False)), 200 + 10 * i)
             for i in range(8)]
    print(f"headband retrained: {band_acc[0]:.3f} ± {band_acc[1]:.3f} (hear-vs-see "
          f"{band_acc[2]:.3f}); random 4: {np.mean([r[0] for r in rand4]):.3f}")

    # ---- constellations
    att = att_sum / cls_n[:, None]
    sal = sal_sum / cls_n[:, None]
    sal_n = sal / sal.max(1, keepdims=True)
    att_rel = att / att.mean(0, keepdims=True)  # class-specific relative to all classes

    def constellation(cs, k=14):
        s = sal_n[cs].mean(0)
        contrast = s / sal_n.mean(0)
        node = s * contrast
        i, j = und_full
        score = att_rel[cs].mean(0) * np.sqrt(node[i] * node[j])
        top = np.argsort(-score)[:k]
        return {"edges": [int(t) for t in top], "edge_score": [float(score[t]) for t in top],
                "nodes": [float(v) for v in node / node.max()]}

    consts = {"hear": constellation([0, 1]), "see": constellation([2, 3])}
    for c, nm in enumerate(CLASS_NAMES):
        consts[nm] = constellation([c], k=10)

    def centroid(cs):
        w = np.array(consts[cs]["nodes"]) ** 2
        return (elec * w[:, None]).sum(0) / w.sum()

    print("hearing constellation centroid (x=right, y=front, z=up mm):",
          centroid("hear").round(1), " seeing:", centroid("see").round(1))

    # ---- scalp sphere (arcs hug it) and approximate 10-20 names for readability
    A = np.c_[2 * elec, np.ones(C)]
    sol = np.linalg.lstsq(A, (elec ** 2).sum(1), rcond=None)[0]
    center, radius = sol[:3], float(np.sqrt(sol[3] + (sol[:3] ** 2).sum()))
    import mne
    std = mne.channels.make_standard_montage("colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020").get_positions()["ch_pos"]
    std_names = [k for k in std if not k.startswith(("T3", "T4", "T5", "T6"))]
    sp = np.array([std[k] for k in std_names]) * 1000.0
    sp_c = np.linalg.lstsq(np.c_[2 * sp, np.ones(len(sp))], (sp ** 2).sum(1), rcond=None)[0][:3]
    u_std = (sp - sp_c) / np.linalg.norm(sp - sp_c, axis=1, keepdims=True)
    u_el = (elec - center) / np.linalg.norm(elec - center, axis=1, keepdims=True)
    labels1020 = [std_names[int(np.argmax(u_std @ u))] for u in u_el]

    def agg(d, fn):
        return [float(fn(d[c])) for c in counts]

    data = {
        "meta": {
            "n_trials": int(N), "n_electrodes": int(C), "patches": int(P), "dim": int(D),
            "classes": CLASS_NAMES, "class_counts": np.bincount(y).tolist(),
            "gat_acc": float(np.mean(R["full"])), "gat_acc_std": float(np.std(R["full"])),
            "linear_probe_acc": float(lin.mean()), "chance": 0.25,
            "confusion": conf.tolist(), "k_neighbors": K_NEIGHBORS,
        },
        "sphere": {"center": center.round(2).tolist(), "radius": round(radius, 2)},
        "electrodes": [{"name": n.replace("EEG ", "E"), "near": labels1020[i],
                        "pos": elec[i].round(2).tolist()} for i, n in enumerate(names)],
        "edges": und_full.T.tolist(),
        "attention": att.round(4).tolist(),
        "saliency": sal_n.round(4).tolist(),
        "constellations": consts,
        "dropout": {
            "counts": counts,
            "random_mean": agg(R["rand"], np.mean), "random_std": agg(R["rand"], np.std),
            "greedy_mean": agg(R["greedy"], np.mean), "greedy_std": agg(R["greedy"], np.std),
            "random_hv": agg(R["rand_hv"], np.mean), "greedy_hv": agg(R["greedy_hv"], np.mean),
            "order": [int(i) for i in consensus],
        },
        "headband": {"electrodes": [int(i) for i in band], "acc": band_acc[0],
                     "acc_std": band_acc[1], "hv_acc": band_acc[2],
                     "random4_acc": float(np.mean([r[0] for r in rand4])),
                     "random4_hv": float(np.mean([r[2] for r in rand4]))},
        "erp": {"t": geo["erp_t"].round(3).tolist(),
                "amp": (geo["erp"] / np.abs(geo["erp"]).max()).round(3).tolist()},
    }
    (OUT / "data.json").write_text(json.dumps(data))
    for name in ("head", "cortex"):
        write_cloud(OUT / f"{name}.json", geo[name])
    print(f"exported web/data ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
