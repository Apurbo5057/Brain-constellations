# Brain Constellations

**How few electrodes does it take to read your brain?**

A graph neural network on top of Meta's frozen **Universal Brain Model** learns which links between 60 EEG electrodes reveal whether a person is **hearing** a tone or **seeing** a checkerboard. The learned graph is then pruned electrode by electrode to find the smallest headset that still works, and the result is drawn as a glowing 3D constellation on a point-cloud head.

<p align="center">
  <a href="media/brain_constellations_720p.mp4"><img src="media/preview.gif" width="340" alt="Brain Constellations: 30 s preview"></a>
  &nbsp;&nbsp;
  <img src="media/poster.png" width="340" alt="The 4-electrode headband on a point-cloud head">
</p>

<p align="center"><b>▶ <a href="media/brain_constellations_720p.mp4">Watch the 30 s video</a></b> · <b>Live page:</b> <code>web/</code> (spin it, switch constellations, switch electrodes off)</p>

---

## Highlights

| | 4-way (hear L/R, see L/R) | Hearing vs seeing |
|---|---|---|
| **GAT on Universal Brain Model tokens, 60 electrodes** | **67.8%** ± 2.6 | **90%** |
| Linear probe on the mean token (the encoder's standard recipe) | 43.3% | — |
| **GAT-selected 4-electrode headband** (P7 · PO5 · PO4 · PO6), retrained | **84.8%** | **97.9%** |
| Random 4-electrode sets, retrained | 54.2% | 84.8% |
| Chance | 25% | 50% |

* **The graph finds the right brain regions without being told where to look.** The *seeing* constellation sits over the visual cortex (PO5, PO4, PO6, P4) and crosses hemispheres: left-field checkerboards light up right-side electrodes and vice versa. The *hearing* constellation sits over the temporo-parietal regions (TP7, P7, CP6).
* **One electrode is enough for hearing vs seeing.** Under GNN-guided removal, hearing-vs-seeing accuracy stays around **90% from 60 electrodes down to 1**. Removing electrodes at random drops 4-way accuracy from 68% to 39%.
* **A 4-electrode consumer-style headband** chosen by the GNN reaches 98% hearing-vs-seeing and 85% 4-way, well above randomly placed headbands (54%).

## What the graph neural network contributes

The Universal Brain Model gives one token per electrode per 0.5 s. The GNN turns these 60 separate tokens into a model of the **scalp as a network**:

1. **Relational decoding.** Each electrode is a node and neighbouring electrodes are linked. Two graph-attention layers let every electrode read its neighbours before deciding, so the model decodes from *patterns across the scalp*, not from isolated sensors. That lifts 4-way accuracy from 43% (linear probe on the pooled token) to **68%**.
2. **Attention = explanation.** GAT attention weights say which links carry the decision. Averaged per stimulus and combined with gradient saliency, they give per-class **constellations**: interpretable sub-graphs that match known auditory and visual anatomy.
3. **One model, any headset.** Electrode-dropout training, plus a graph that **re-wires itself** among the electrodes still on (k-nearest neighbours on the scalp), lets a single trained network run on any subset of electrodes. That's what makes the "smallest headset" search cheap: thousands of candidate headsets are scored in seconds instead of retraining for each one.
4. **Electrode-aware readout.** Besides mean/max pooling, each electrode casts its own learned vote, summed over the electrodes that are switched on. The model keeps *which electrode said what* and still works on arbitrary subsets.
5. **Guided pruning.** Greedy backward elimination on the GNN removes the electrode whose loss hurts least, on validation trials, and is scored on unseen test trials. It finds headbands that beat random placements by about 30 points.

```
EEG (60 ch) ─► Universal Brain Model (frozen) ─► 60 nodes × 2 tokens × 768-d
                                                   │
                     scalp k-NN graph (k = 4) ─────┤   re-wires when electrodes are removed
                                                   ▼
            2 × GATConv ─► mean ⊕ max pool  +  per-electrode votes ─► 4 classes
                 │
                 ├─ attention × saliency ─► hearing / seeing constellations
                 └─ greedy electrode removal ─► accuracy vs #electrodes ─► best 4-electrode headband
```

## Gallery

| Constellations (all learned links) | Stimulus replay | Electrode dropout |
|---|---|---|
| ![](media/screens/explore.png) | ![](media/screens/stimulus.png) | ![](media/screens/dropout.png) |

![Video frames](media/screens/video_frames.png)

## Repository layout

```
├── prep.py                 # stage 1: trials → Universal Brain Model embeddings + head/cortex geometry + ERPs
├── train.py                # stage 2: GAT, cross-validation, constellations, dropout simulation, headband
├── record.py               # stage 3: renders the 30 s video frame by frame (Chrome + ffmpeg)
├── web/                    # the live three.js page (no build step, three.js vendored)
│   ├── index.html, main.js
│   └── data/               # exported results + point clouds (ready to view)
├── tools/
│   ├── fetch_sample.py     # fast parallel download of the MNE sample dataset
│   ├── browser.py          # headless Chrome over CDP (GPU WebGL)
│   └── preview.py          # screenshots of every mode for visual QA
├── media/                  # preview GIF, video, poster, screenshots
├── docs/project_plan.md
├── requirements-ubm.txt    # stage 1 env (torch ≥ 2.10)
└── requirements-gnn.txt    # stage 2–3 env (CUDA torch + torch-geometric)
```

## Quick start

**Just view it:** the exported results are committed.

```bash
python -m http.server 8000 --directory web     # open http://localhost:8000
```

**Reproduce everything:**

```bash
# data (1.5 GB) – or let MNE download it
python tools/fetch_sample.py <MNE_DATA dir>

# 1. embeddings (separate env: the Universal Brain Model needs torch>=2.10)
python -m venv .venv && .venv/Scripts/pip install -r requirements-ubm.txt
MNE_DATA=<dir> .venv/Scripts/python prep.py --size base

# 2. graph learning (CUDA torch env)
python -m venv .venv-gnn --system-site-packages && .venv-gnn/Scripts/pip install -r requirements-gnn.txt
.venv-gnn/Scripts/python train.py          # ~8 min on an RTX 4070 Ti

# 3. video
.venv-gnn/Scripts/python record.py         # → out/brain_constellations.mp4
```

Page URL options: `?mode=stimulus|dropout`, `?group=hear|see|hear_left|hear_right|see_left|see_right`, `?tour`, `?video=1&w=1080&h=1350`.

## The live page

* **Constellations:** all learned links, brightness = GAT attention. Chips switch to the hearing or seeing constellation, or to one of the 4 stimuli.
* **Stimulus:** replays the averaged EEG response (−200 → 800 ms, slowed 4×). Electrodes, scalp and cortex glow with the signal and pulses surge along the links.
* **Dropout:** electrodes blink out in the GNN's greedy order or at random, the arcs re-wire, and the accuracy gauge and curve follow. A slider scrubs from 60 electrodes to 1.
* **Tour:** the same 30 s cinematic sequence as the video.

## Method details

* **Data:** MNE "sample" auditory/visual recording, event codes 1–4 (289 trials, 60 EEG channels).
* **Encoder:** `facebook/universal-brain-base`, frozen. One window 0–1 s after stimulus onset gives 2 tokens of 0.5 s per electrode, concatenated into a 1,536-d node feature.
* **GNN:** learned electrode-position encoding → 2 × GATConv (4 heads, then 1) with residuals and LayerNorm → mean ⊕ max pooling plus per-electrode votes. AdamW, one-cycle LR, label smoothing, input dropout 0.7, electrode-dropout augmentation.
* **Evaluation:** 5-fold stratified CV with an inner validation split for model selection. All reported accuracies are on held-out test folds.
* **Headband:** the 4 last survivors of the consensus greedy order across folds, retrained from scratch on only those 4 electrodes (5-fold CV), against 8 random 4-electrode sets.
* **Visuals:** three.js with custom point-sprite shaders, scalp-hugging tube arcs with travelling pulses, and Unreal bloom. Head and cortex come from the subject's own MRI surfaces, with electrodes at their digitised positions. 10-20 names are nearest-neighbour approximations.

## Credits

Data: [MNE-Python sample dataset](https://mne.tools/stable/documentation/datasets.html#sample). Encoder: [Universal Brain Model](https://github.com/facebookresearch/universal-brain) (code MIT, weights CC BY-NC 4.0). Graph layers: [PyTorch Geometric](https://pyg.org). Rendering: [three.js](https://threejs.org).
