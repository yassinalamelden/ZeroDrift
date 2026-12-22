# Wi-Fi attack detection (issue #15)

This section tests whether our approach carries over to a second kind of data: 802.11 Wi-Fi frames instead of program files. We train LightGBM and a residual MLP to tell normal Wi-Fi frames from 11 kinds of attack, check how well they catch attacks they never saw, and test whether they rely on the lab's radio setup. Every number comes from a CSV in `results/`, and the commands to rebuild them are at the end.

## The data

We use the **WPA3 Attacks Dataset** (Halbouni, Ong and Leow, Multimedia University; Mendeley Data, doi:10.17632/cxx5t5nw7z.3; licence CC BY 4.0). A WPA3 access point and four client stations were recorded, about 15 minutes per scenario, in a lab while attack tools ran against them. The authors exported each capture from Wireshark 4.4.8 to CSV, one row per frame with 153 Wireshark fields, and labelled each frame as `Normal` or as the attack it belongs to.

| Capture | Frames | Attack frames |
|---|---|---|
| SAE_Auth (SAE authentication flood) | 740,999 | 64,153 |
| ForcedWPA2_WPA3Only (downgrade) | 551,295 | 166 (`Downgrade_Attempt_Failed`) |
| WPA3_Trans_Downgrade | 558,623 | none: the attack failed, all frames are normal |
| Aggreattack (frame aggregation) | 35,832 | 261 |
| ARP_Spoof / DNS_Spoof / SSL_Stripping | 26,876 / 26,670 / 17,149 | 965 / 628 / 1,190 |
| EvilTwin | 540,260 | 12,514 |
| RogueAP | 414,792 | 171,904 |
| BeaconFlood | 364,201 | 9,605 |
| Deauth | 722,606 | 207,222 |
| Disasso (disassociation) | 516,003 | 11,692 disassociation + 12,289 deauthentication |

That gives 12 classes: normal traffic and 11 attacks. The disassociation tool also sends deauthentication frames, which join the Deauth class.

## How we use it

**Thinning.** Each class in each capture is thinned evenly over time to at most 100,000 frames, so the large normal traffic shrinks and small attacks keep every frame. That leaves 1.05 million frames.

**Split in time.** Inside each capture, the frames of each class are cut in time order: the first 70% for training, the next 15% for validation and the last 15% for test, with 1% of each group left out at each cut so neighbouring frames do not leak across. Splitting per class keeps an attack that happens in one burst from landing only in the training part. Result: 755,858 training, 142,406 validation and 153,347 test frames.

**Dropped columns.** The dataset's CSVs have no 802.11 addresses, IP addresses or SSIDs to begin with. The identifiers they do have are removed: the MAC and IP addresses inside ARP, DHCP and DNS fields, frame numbers, raw times, sequence numbers, ports and payloads. (The drop list in config also names the 802.11 and IP address fields, so a capture exported with them is handled the same way.) They identify the lab's devices and sessions rather than describe an attack, so a model could score well by recognising the attacker's laptop. The remaining fields become 187 numbers (numeric fields, a "present" flag for fields that are often empty, and one-hot columns for short text fields), fitted on training frames only.

**Models.** LightGBM (multiclass) and a residual MLP built from ZeroDrift's residual block (three blocks of 256, 256 and 128, about 0.4 M parameters). Both predict one of the 12 classes. For the attack-versus-normal numbers, a frame's score is 1 − P(normal), and the decision threshold is the one that gives 1% false alarms on the validation frames, as in the main project.

**Settings, chosen on validation only.**
- **Stopping:** both models stop on validation macro F1. LightGBM's validation loss starts rising after 3 rounds, long before its F1 stops improving.
- **MLP class weights:** fully balanced class weights (1/count) made the MLP call 32% of normal frames RogueAP. We use 1/√count instead.
- **LightGBM tuning:** we tried 8 settings (learning rate 0.1 or 0.03, 15 or 63 leaves, at least 50 or 1,000 frames per leaf). Validation macro F1 was the rule, set before the search. The winner was learning rate 0.03, 15 leaves and 1,000 frames per leaf: validation macro F1 0.856 against 0.776 with the first settings (`results/wifi_tuning.csv`). These choices were made after seeing validation results.

## Results

Test frames, the last 15% of each capture:

| | LightGBM | MLP |
|---|---|---|
| Attack frames caught at 1% false alarms (TPR) | 0.453 | **0.692** |
| TPR at 0.1% false alarms | 0.407 | **0.676** |
| ROC-AUC (attack vs normal) | **0.975** | 0.973 |
| False alarms at the validation threshold | **0.26%** | 0.83% |
| Macro F1 over the 12 classes | **0.829** | 0.685 |
| Accuracy over the 12 classes | **0.919** | 0.867 |

Share of each class named correctly (recall), test frames:

| Class | Test frames | LightGBM | MLP |
|---|---|---|---|
| Normal | 115,763 | 0.931 | 0.854 |
| Deauth | 11,392 | 0.996 | 0.997 |
| Disassoc | 1,636 | 1.000 | 1.000 |
| BeaconFlood | 1,344 | 1.000 | 0.999 |
| SAE_Auth | 8,981 | 1.000 | 1.000 |
| EvilTwin | 1,751 | 0.989 | 0.001 |
| RogueAP | 12,033 | 0.653 | 0.860 |
| SSL Stripping | 166 | 0.771 | 0.910 |
| ARP_Spoofing | 135 | 0.378 | 1.000 |
| DNS_Spoofing | 87 | 0.954 | 0.839 |
| AggregationAttack | 36 | 0.667 | 0.861 |
| Downgrade_Attempt_Failed | 23 | 0.174 | 0.130 |

**The flooding attacks are solved.** Deauthentication, disassociation, beacon flooding and SAE authentication floods are caught almost perfectly by both models: each sends many frames of one management type.

**RogueAP sets a ceiling on detection.** A rogue access point's frames are ordinary beacons, data and control frames, in almost the same proportions as the real access point's. They differ only by which device sent them, and the dataset's CSVs leave out the 802.11 addresses (we would drop them anyway, for the reason above). At the 1% threshold neither model flags more than about 4% of RogueAP frames. RogueAP holds 32% of all test attack frames, so no model here can catch much more than 68–69% of attack frames at 1% false alarms. The MLP's 0.692 is at that ceiling: it flags nearly every frame of the other attacks.

**LightGBM names classes better but flags fewer frames.** Tuning raised LightGBM's macro F1 to 0.829, the best of all runs. Its attack scores are less spread out than the MLP's: it names 99.6% of deauthentication frames correctly, but its score for most of them stays just under the 1% threshold, so only 15% are flagged. This is why its TPR at 1% false alarms (0.453) is lower than before tuning (0.676). The 8 settings tried gave validation TPRs between 0.56 and 0.68, so this number depends on the settings more than macro F1 does.

**EvilTwin is caught as an attack, not by name.** The MLP flags 100% of EvilTwin frames but calls them Deauth: the evil-twin tool knocks clients off with deauthentication frames, which look like the Deauth class. LightGBM names them correctly, using the radio fields (see below).

## Attacks the models never saw

For each attack, both models were trained again without it (on a smaller sample: at most 20,000 frames per class and capture), then tested on whether its test frames are still flagged at the 1% threshold (`results/wifi_unseen.csv`).

| Left out of training | Test frames | LightGBM | MLP |
|---|---|---|---|
| Deauth | 4,359 | 0.000 | **1.000** |
| Disassoc | 1,636 | 0.987 | **1.000** |
| BeaconFlood | 1,344 | 0.000 | **1.000** |
| SAE_Auth | 2,248 | 0.000 | **1.000** |
| EvilTwin | 1,751 | 0.001 | **1.000** |
| SSL Stripping | 166 | 0.000 | **0.422** |
| ARP_Spoofing | 135 | 0.000 | 0.000 |
| DNS_Spoofing | 87 | 0.000 | 0.000 |
| AggregationAttack | 36 | 0.000 | 0.000 |
| RogueAP | 2,674 | 0.010 | 0.005 |
| Downgrade_Attempt_Failed | 23 | 0.000 | 0.000 |

False alarms stayed near 1% (LightGBM 0.6%, MLP 1.1% on average).

**This is the clearest difference between the two models.** The MLP still catches every flooding attack it has never seen. Its representation has learned what "too many management frames of one kind" looks like, so a new flood falls in the same region. LightGBM learns each attack's own split points and catches a new attack only when it closely resembles a known one (disassociation, after training on deauthentication). Neither model can find a new higher-layer attack (ARP, DNS, aggregation), which looks like ordinary traffic frame by frame.

## Does the model rely on the lab's radios?

Signal strength and channel fields can identify the attacker's radio: they say how far the attacker's laptop was from the sensor, not what it did. We trained both models again without the radiotap and radio-information fields (173 features instead of 187).

| | LightGBM with / without radio | MLP with / without radio |
|---|---|---|
| TPR at 1% false alarms | 0.453 / 0.649 | 0.692 / 0.680 |
| Macro F1 | 0.829 / 0.682 | 0.685 / 0.692 |
| EvilTwin recall | 0.989 / **0.000** | 0.001 / 0.001 |
| RogueAP recall | 0.653 / 0.348 | 0.860 / **0.446** |

**LightGBM's EvilTwin detection came entirely from the radio fields**: without them it falls from 0.99 to 0.00. RogueAP recall also halves for both models. These classes are recognised partly by where the attacker's radio was, which would not carry over to another building. The MLP's overall numbers barely change, so its attack-versus-normal detection does not depend on the radio fields. (LightGBM's TPR rises without them, another sign that this number is unstable for LightGBM.)

## Drift inside the captures

`python -m train.train_wifi --drift-check` trains a model to tell normal frames from the training period apart from normal frames from the test period of the same captures. A ROC-AUC of 0.5 would mean they look alike. **It reaches 0.806** (`results/wifi_drift.csv`), mostly from frame length (28% of the model's gain), signal strength (21%) and frame duration (16%).

So even within captures of about 15 minutes, normal traffic changes enough for a model to notice. This is why LightGBM's validation loss rises after a few rounds, and why slower, broader trees (learning rate 0.03, at least 1,000 frames per leaf) worked best. It is the same lesson as the main project, on a second kind of data.

## On the /logs page

When the web demo (`python -m app.web.server`) finds `checkpoints/wifi/mlp.pt`, the `/logs` page scores every frame of an uploaded Wireshark CSV with the MLP, if the CSV has at least 90% of the 97 columns the model reads (`wifi.viewer.model_min_columns`). A frame over the saved threshold (1% false alarms on validation) gets the alert "Wi-Fi model: <attack>", unless a rule already marked it, and the "Wi-Fi attack model" card counts the flagged frames by attack. When the CSV has the dataset's `Label` column, the card also shows the share of attack and normal frames flagged.

The Wi-Fi sample (`python scripts/make_sample_logs.py`) is 20,000 consecutive frames of the deauthentication capture, starting where the Deauth frames enter the test period, so the model never trained on its attack frames. The normal frames in that window come from normal traffic's training period, because each class is split in time on its own. On it the MLP flags all 14,376 Deauth frames and none of the 5,624 normal frames. The dataset's CSVs have no device addresses, so the page shows all frames in one lane.

## Limits

- **One lab, four stations, about 15 minutes per scenario** (8.5 minutes for beacon flooding, 58 for the SAE flood). Every number here could change on another network. The test frames come from the same captures as the training frames, later in time, so this measures short-term drift only.
- **Labels come from the scenario.** The authors labelled frames by the attack running in that capture. Frames that the attack tool sends but that look normal, such as the RogueAP frames, can only be separated with the device addresses, which the CSVs do not include.
- **Small classes.** Downgrade_Attempt_Failed (23 test frames), AggregationAttack (36) and DNS_Spoofing (87) have few test frames, so their recall moves a lot with a handful of frames.
- **One seed, and LightGBM's TPR is unstable.** Across 8 reasonable settings its validation TPR at 1% false alarms ranged from 0.56 to 0.68, so differences of this size are not meaningful.
- **Frame by frame.** Each frame is judged alone. Counting frames per device per second, as the log viewer's disconnect-burst card does when a capture has addresses, would catch floods more robustly, and knowing the list of legitimate access points would catch RogueAP and EvilTwin.

## How to rebuild these numbers

Download the dataset into `data/raw/wpa3/` (git-ignored), then:

```
python -m data.wifi                                  # captures, columns, labels and split sizes
python -m train.train_wifi --tune                    # results/wifi_tuning.csv (validation only)
python -m train.train_wifi                           # results/wifi.csv, results/wifi_classes.csv, checkpoints/wifi/
python -m train.train_wifi --unseen --skip-main      # results/wifi_unseen.csv
python -m train.train_wifi --no-radio                # rows named *_noradio
python -m train.train_wifi --drift-check             # results/wifi_drift.csv
```

All settings are under `wifi:` in `configs/config.yaml`; seeds are fixed (`seed: 42`). The runs take about 10 minutes in total on the laptop with a GPU. `notebooks/wifi_results.ipynb` draws the charts from these CSVs without training anything.

## Reference

Halbouni, A., Ong, L.-Y. and Leow, M.-C. WPA3 Attacks Dataset. Mendeley Data, version 3. doi:10.17632/cxx5t5nw7z.3. Licence CC BY 4.0.
