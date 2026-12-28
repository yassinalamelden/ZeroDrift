---
title: ZeroDrift
emoji: 🔍
colorFrom: green
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Neural malware detection under concept drift (EMBER2024)
---

# ZeroDrift: live demo

Deep Learning course project, CSE Department, E-JUST, December 2026.

ZeroDrift is a residual MLP malware detector trained on the EMBER2024 feature vectors of Windows .NET programs. This
Space runs the real model:

- **`/`** the story: results against LightGBM, drift over a year, continual updates, the embedding map.
- **`/explorer`** pick a real test or challenge file, or paste one EMBER2024 feature record, and see the score, the
  decision at the 1% false-alarm threshold, the 8 most similar training files, and LightGBM's verdict.
- **`/logs`** upload Zeek logs or a Wireshark CSV of Wi-Fi frames (or load a sample). Wi-Fi frames are scored by the
  Wi-Fi attack model, and downloaded files whose SHA-256 is in EMBER2024 get ZeroDrift's verdict.

**Safety and privacy.**
- **Features only.** The demo reads feature vectors and feature records only. No program file is accepted, stored or
  run.
- **Addresses hashed.** Every MAC and IP address in an uploaded log is replaced by a keyed hash as it is read.
- **Memory only.** Uploads stay in memory only, and are forgotten after 30 idle minutes or on "Forget this upload".

Code, report and results: https://github.com/yassinalamelden/ZeroDrift ·
Website: https://yassinalamelden.github.io/ZeroDrift/

## Data and credits

- **EMBER2024** (R. J. Joyce et al., KDD 2025), Apache License 2.0:
  https://github.com/FutureComputing4AI/EMBER2024 and https://huggingface.co/datasets/joyce8/EMBER2024.
  - **What this Space includes:** the labels and metadata of the .NET test, challenge and training files, and the
    model's scores and embeddings of them.
  - **Not included:** program files.
- **WPA3 Attacks Dataset** (A. Halbouni, L.-Y. Ong, M.-C. Leow; Mendeley Data, doi:10.17632/cxx5t5nw7z.3), CC BY 4.0.
  The Wi-Fi sample is 20,000 frames of its deauthentication capture.
- **The Zeek sample** is constructed, not real traffic.
