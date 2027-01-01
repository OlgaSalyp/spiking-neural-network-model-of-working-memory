# Working Memory Under Rapid Visual Stimuli Shifts

Nengo-based recurrent spiking neural network model of rapid visual stimuli switching effect on working memory stability

Author: Olga Y. Salyp

Technologies: Python · Nengo · Nengo SPA · Spiking Neural Networks · Neuromorphic Computing

## 1. Project Overview

Short-form video platforms expose users to rapidly changing visual stimuli designed to capture attention. This continuous stream of changing content may place demands on cognitive systems involved in attention and working memory.

Research has reported associations between short-form video engagement, attention, and memory function (Al-Leimon et al., 2025). However, the circuit-level mechanisms through which frequent external context changes may interfere with working memory representations remain poorly understood.

This project investigates how rapid visual context switching affects the stability of working memory representations using a neural network model developed with Python, Nengo, and Nengo Semantic Pointer Architecture (SPA). The code was writen for visualization on Nengo GUI.



The aim of this project is to model how do fast-changing visual stimuli affect the stability and maintenance of information in working memory networks.

The longer-term goal is to develop a more biologically inspired spiking neural network model incorporating attention, motivation, and dopamine-related learning mechanisms.

## 2. Research Objectives

The project aims to:
1. Develop a biologically inspired neural network model of working memory;
2. Implement a visual input system simulating rapidly changing external stimuli, that could simply mimic the short-format videos;
3. Investigate how frequent visual context changes influence the stability of neural representations.



## 3. Current Model — 2026 Nengo School

During the 2026 Nengo School, I developed an initial simplified version of the model using Nengo and Nengo SPA.

The model simulates a neural network that receives information, maintains it over a short period, and retrieves it when requested. During memory maintenance, the network is exposed to changing visual inputs representing natural and distracting contexts.

## Main model components

Visual input generation: channels of natural and changing visual stimulus representations that simulates the natural environment and short fast-changing context;

Visual input representation (ens_visual_input): represents incoming visual information in the network.

Working memory encoding and maintenance (ens_memory): storage and maintains information over time;

Similarity-based interference (scaling): models interference between external input and internally maintained representations (memory);

Fatigue and adaptation mechanism: Explores how repeated stimulation may influence network responses;

Cue-based memory retrieval (cue_input, unbind, recall_value): retrieves stored information using a retrieval cue.

## Initial observations

In the initial model, rapidly changing visual input disrupted neural activity associated with maintaining information in working memory,and reduce the accuracy of the requested from the memory information;

These preliminary results suggest that frequent external context changes may shift network dynamics away from stable information maintenance and thus weaken the memory representation .

// This is an exploratory computational result, not yet evidence of a biological mechanism or a validated model of human short-form video consumption.

Note: The current prototype uses a mixture of Nengo ensemble configurations, including Direct-mode and spiking LIF neuron models. The transition towards a more consistently spiking network is part of the planned development.

## 5. Long-term research direction

The long-term objective is to investigate the mechanisms of how rapidly changing visual environments interact with working memory and attention



## 6. References

Al-Leimon, O., Pan, W., Jaber, A.-R., Al-Leimon, A., Jaber, A. R., Aljahalin, M., & Dardas, L. A. (2025). Reels to Remembrance: Attention Partially Mediates the Relationship Between Short-Form Video Addiction and Memory Function Among Youth. Healthcare, 13(3), 252. https://doi.org/10.3390/healthcare13030252

Katori, Y., Sakamoto, K., Saito, N., Tanji, J., Mushiake, H., & Aihara, K. (2011). Representational Switching by Dynamical Reorganization of Attractor Structure in a Network Model of the Prefrontal Cortex. PLoS Computational Biology, 7(11), e1002266. https://doi.org/10.1371/journal.pcbi.1002266

Wei, M., Liu, J., Wang, H., Li, Q., & Dong, G.-H. (2026). Fragmented learning from short videos modulates neural activity and connectivity during memory retrieval. npj Science of Learning, 11, Article 15. https://www.nature.com/articles/s41539-025-00399-y

Project status: Exploratory prototype — under development.

## Citation

A formal citation will be provided following archival publication of a specific version of this project through Zenodo.
