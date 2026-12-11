"""Stage 1: cut the MNE sample recording into the 4 stimulus classes, embed every trial
with the frozen Universal Brain Model, and export the head / cortex / electrode geometry
and per-class ERPs used by the 3D page.

Outputs  cache/embeddings.npz  and  cache/geometry.npz
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DRIVE = ROOT.parent  # E:/Apurbo — everything stays on E:
os.environ.setdefault("MNE_DATA", str(DRIVE / "mne_data"))
os.environ.setdefault("HF_HOME", str(DRIVE / "hf_cache"))
os.environ.setdefault("TMP", str(DRIVE / "tmp"))
os.environ.setdefault("TEMP", str(DRIVE / "tmp"))

import argparse

import mne
import numpy as np
import torch

CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)
CLASSES = {1: "hear_left", 2: "hear_right", 3: "see_left", 4: "see_right"}
WINDOW = 1.0  # seconds after stimulus onset -> 2 tokens of 0.5 s per electrode


def load_raw():
    root = Path(os.environ["MNE_DATA"]) / "MNE-sample-data"
    if not (root / "MEG" / "sample" / "sample_audvis_raw.fif").exists():
        root = mne.datasets.sample.data_path(path=os.environ["MNE_DATA"])
    path = root / "MEG" / "sample" / "sample_audvis_raw.fif"
    raw = mne.io.read_raw_fif(path, preload=False, verbose="error")
    return root, path, raw


def trial_events(raw):
    events = mne.find_events(raw, stim_channel="STI 014", verbose="error")
    events = events[np.isin(events[:, 2], list(CLASSES))]
    t = (events[:, 0] - raw.first_samp) / raw.info["sfreq"]
    keep = t + WINDOW < raw.times[-1]
    return events[keep], t[keep]


def embed(path, onsets, size):
    from universal_brain import load_encoder, load_processor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    processor = load_processor(size, device="eeg")
    encoder = load_encoder(size, device="eeg").to(dev).eval()
    inputs = processor(path, starts=list(map(float, onsets)), duration=WINDOW)
    x, pos = inputs["x"], inputs["channel_positions"]
    n_win, n_ch, _ = x.shape
    print(f"processor: x {tuple(x.shape)}  positions {tuple(pos.shape)}")
    out = []
    with torch.no_grad():
        for i in range(0, n_win, 32):
            tok = encoder(x=x[i:i + 32].to(dev), channel_positions=pos[i:i + 32].to(dev))
            out.append(tok.float().cpu())
    tok = torch.cat(out)  # (trials, channels * patches, dim)
    n_patch = tok.shape[1] // n_ch
    print(f"tokens {tuple(tok.shape)} -> {n_ch} channels x {n_patch} patches")
    return tok, n_ch, n_patch, pos[0].numpy(), x


def token_layout(tok, n_ch, n_patch, channel_major):
    """(trials, tokens, dim) -> (trials, channels, patches, dim)."""
    if channel_major:
        return tok.reshape(len(tok), n_ch, n_patch, -1)
    return tok.reshape(len(tok), n_patch, n_ch, -1).transpose(1, 2)


def probe_order(size, x, pos, n_ch, n_patch):
    """Tokens are channel-major or patch-major: perturb one input channel and see which
    token slots move most."""
    from universal_brain import load_encoder

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = load_encoder(size, device="eeg").to(dev).eval()
    a = x[:1].clone().to(dev)
    p = torch.as_tensor(pos)[None].to(dev).float()
    b = a.clone()
    b[0, 5] = b[0, 5] * -3 + 2.0  # perturb channel 5 only
    with torch.no_grad():
        ta, tb = enc(x=a, channel_positions=p)[0], enc(x=b, channel_positions=p)[0]
    d = (ta - tb).norm(dim=-1).cpu()
    cm = d.reshape(n_ch, n_patch).sum(1)  # channel-major hypothesis
    pm = d.reshape(n_patch, n_ch).sum(0)  # patch-major hypothesis
    cm_ok = cm.argmax().item() == 5 and cm[5] / cm.mean() > pm[5] / pm.mean()
    print(f"token order probe: channel-major={cm_ok} "
          f"(cm ratio {cm[5] / cm.mean():.2f}, pm ratio {pm[5] / pm.mean():.2f})")
    return cm_ok


def geometry(root, raw, ch_names):
    """Scalp + cortex point clouds and electrode positions, all in the head frame (mm)."""
    subjects = root / "subjects"
    tf = root / "MEG" / "sample" / "sample_audvis_raw-trans.fif"
    if tf.exists():
        trans = mne.read_trans(tf)
    else:  # the forward solution stores the same MRI<->head transform
        fwd = root / "MEG" / "sample" / "sample_audvis-meg-oct-6-fwd.fif"
        trans = mne.read_forward_solution(fwd, verbose="error")["mri_head_t"]
    mri2head = trans["trans"] if trans["from"] == mne.io.constants.FIFF.FIFFV_COORD_MRI \
        else np.linalg.inv(trans["trans"])

    def to_head(p):  # p in metres, MRI frame
        return (p @ mri2head[:3, :3].T + mri2head[:3, 3]) * 1000.0

    rng = np.random.default_rng(0)

    def sample_surface(rr, tris, n):
        a, b, c = rr[tris[:, 0]], rr[tris[:, 1]], rr[tris[:, 2]]
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        idx = rng.choice(len(tris), n, p=area / area.sum())
        u, v = rng.random((2, n))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        pts = a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
        nrm = np.cross(b - a, c - a)[idx]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        return pts, nrm

    head_file = next(f for f in [subjects / "sample/bem/sample-head-dense.fif",
                                 subjects / "sample/bem/sample-head.fif"] if f.exists())
    surf = mne.read_bem_surfaces(head_file, verbose="error")[0]
    hp, hn = sample_surface(surf["rr"], surf["tris"], 70000)
    head = to_head(hp)
    head_n = hn @ mri2head[:3, :3].T

    cortex = []
    for hemi in ("lh", "rh"):
        rr, tris = mne.read_surface(subjects / f"sample/surf/{hemi}.pial", verbose="error")
        p, _ = sample_surface(rr / 1000.0, tris, 45000)
        cortex.append(to_head(p))
    cortex = np.concatenate(cortex)

    picks = [raw.ch_names.index(c) for c in ch_names]
    elec = np.array([raw.info["chs"][i]["loc"][:3] for i in picks]) * 1000.0
    # snap electrodes onto the scalp cloud (slightly outside) for a clean look
    snapped = []
    for e in elec:
        j = np.argmin(((head - e) ** 2).sum(1))
        snapped.append(head[j] + head_n[j] * 3.0)
    return head.astype(np.float32), cortex.astype(np.float32), np.array(snapped, np.float32), elec


def erps(raw, events, ch_names):
    r = raw.copy().pick(ch_names).load_data(verbose="error")
    r.filter(1.0, 30.0, verbose="error")
    ep = mne.Epochs(r, events, event_id={v: k for k, v in CLASSES.items()}, tmin=-0.2,
                    tmax=0.8, baseline=(None, 0), preload=True, verbose="error")
    ep.resample(50, verbose="error")
    return np.stack([ep[name].average().data for name in CLASSES.values()]), ep.times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="base", choices=["xtiny", "tiny", "small", "base"])
    args = ap.parse_args()

    root, path, raw = load_raw()
    events, onsets = trial_events(raw)
    labels = events[:, 2] - 1
    print(f"{len(events)} trials:", {CLASSES[k]: int((events[:, 2] == k).sum()) for k in CLASSES})

    tok, n_ch, n_patch, pos, x = embed(path, onsets, args.size)
    channel_major = probe_order(args.size, x, pos, n_ch, n_patch)
    feats = token_layout(tok, n_ch, n_patch, channel_major).numpy().astype(np.float32)  # (N, C, P, D)

    eeg_names = [c for c in raw.copy().pick("eeg").ch_names]
    if len(eeg_names) != n_ch:  # processor dropped some channel (e.g. a bad one)
        good = [c for c in eeg_names if c not in raw.info["bads"]]
        assert len(good) == n_ch, (len(eeg_names), len(good), n_ch)
        eeg_names = good
    print(f"{n_ch} electrodes")

    head, cortex, elec, elec_raw = geometry(root, raw, eeg_names)
    erp, erp_t = erps(raw, events, eeg_names)

    np.savez_compressed(CACHE / "embeddings.npz", feats=feats, labels=labels,
                        onsets=onsets, ch_names=np.array(eeg_names), mni=pos)
    np.savez_compressed(CACHE / "geometry.npz", head=head, cortex=cortex, elec=elec,
                        elec_raw=elec_raw, erp=erp.astype(np.float32), erp_t=erp_t)
    print("saved", feats.shape)


if __name__ == "__main__":
    main()
