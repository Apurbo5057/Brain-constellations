Brain Constellations: how few electrodes does it take to read your brain?

The idea: put a graph neural network on top of Meta's new Universal Brain Model. The GNN learns which links between EEG electrodes reveal whether a person is hearing or seeing something. Then you switch electrodes off one by one to find the smallest headset that still works. The result is a glowing 3D constellation on a point-cloud head, close to the look of Meta's demo.

Graph learning core

Data: MNE's "sample" recording, where a person hears tones and sees checkerboards on the left or right. It's the same data the Universal Brain Model's own tutorial uses, so it's quick to start.
Nodes: the 60 EEG electrodes. Each one carries its Universal Brain Model embedding for every half second. The model stays frozen and the small sizes run on a CPU.
Edges: neighboring electrodes on the scalp. A graph attention network (GAT) learns which links matter, and the attention weights become how bright each edge glows.
Task: tell apart 4 stimuli: hear left, hear right, see left, see right.
Explain: extract a subgraph for each class. You should see a "hearing constellation" over the temples and a "seeing constellation" at the back of the head.
Simulation: remove electrodes, first at random and then by smart greedy removal, and plot accuracy against electrode count. Then find the best 4-electrode "headband". That makes a real-life question: could a cheap consumer headset do this?

Visuals (three.js on black)

A white point-cloud head with the 60 electrodes as glowing nodes at their real positions.
Orange arcs hugging the scalp, with pulses flowing along them as the stimulus plays.
Dropout mode: electrodes blink out, the arcs reroute, and an accuracy meter holds or falls.
Output: a 20–30 s MP4 for LinkedIn plus a live page people can spin.

Build steps

Install universal-brain, mne and torch-geometric, then download the MNE sample data.
Cut the 4 stimulus types into trials and embed each trial with the Universal Brain Model.
Build the electrode graph and train a 2-layer GAT with cross-validation.
Pull out the attention maps and per-class subgraphs, then run the dropout simulation.
Export everything to JSON, build the three.js page with bloom, and record the video.

Why it fits in 3–4 hours: the dataset is small, the encoder is frozen, and the GNN trains in seconds on your 4070, so most of your time goes into the 3D visual.

Is it novel? Partly. GNNs on EEG electrode graphs already exist. What's new is putting one on top of a brain foundation model released two days ago and asking the "smallest headset" question.

LinkedIn hook: "Meta released a universal brain model this week. I put a graph neural network on top and asked: how few electrodes does it take to tell if you're hearing or seeing?"