# app/: WP6 Gradio demo. Owner: Moamen

```bash
python -m app.demo                       # checkpoint zerodrift of data.file_type, at http://127.0.0.1:7860
python -m app.demo --run old_window      # any checkpoint in checkpoints/<file_type>/
python -m app.demo --share               # also a temporary public link, e.g. for the presentation
```

![The demo showing a challenge file that ZeroDrift misses](screenshot.png)

Pick a test or challenge file (any file, malware, clean files, caught or missed malware, false alarms), or paste one EMBER2024 feature record (one JSON line of the dataset). The page shows:

- the malware probability and the decision at the threshold that gives 1% FPR on the validation weeks,
- the truth, family and week of the file and, for challenge files, how many antivirus engines detect it today,
- the 8 most similar training files in the 128-number embedding,
- where the file lands on the UMAP map of the training files.

Needs the arrays (`python -m scripts.download_data`) and the checkpoint. The map needs `python -m eval.embeddings`, and the antivirus counts need `python -m eval.error_analysis`; without them the page still works. A pasted record goes through the official EMBER2024 extractor, so it gets the same score as the same file in our arrays.

**Safety:** the app reads feature vectors and feature records only. It never accepts or opens a program file.

- [x] Pick a test or challenge sample, show the probability and the decision at the 1% FPR threshold
- [x] Nearest training files in embedding space, and the position on the map
- [x] Score a pasted feature record

## Option 2: web app (FastAPI)

```bash
python -m app.web.server                 # http://127.0.0.1:8000
python -m app.web.server --port 8080     # another port; --host 0.0.0.0 to open it to the network
```

A FastAPI server (`app/web/server.py`) and plain HTML, CSS and JavaScript (`app/web/static/`), no build step. It reuses the model and data code of `app.demo`. The design follows the team's Figma file (ZeroDrift Demo Site) and Nour's build notes. Two pages:

- **`/` the story:** the problem, the results table (LightGBM wins every row, and the page says so), drift over a year (weekly TPR, false alarms and F1, with the week-59 dip), how models age, continual learning (frozen vs updated, the recalibration callout, every update strategy with its 95% CI), the UMAP map (pinch, drag, +/- buttons, three colourings, missed files highlighted), where it fails, and the team. Every chart has a table view.
- **`/explorer` one file at a time:** a list of real test and challenge files (filter by any file, malware, clean, caught, missed, false alarms), the verdict ("Missed: the model said clean." in red for missed malware), the threshold bar, the 8 nearest training files on the map, **ZeroDrift and LightGBM side by side**, a **what-if slider** for the false-alarm rate, search by sha256 or family, and pasting a feature record. It opens with a real file already loaded; the URL (`?split=challenge&row=73`) opens a given file.
- **`/logs` network logs (issue #15):** upload Zeek logs (TSV or JSON lines: conn, dns, files and others) or a Wireshark CSV of 802.11 frames, up to 50 MB. The page shows summary cards (top talkers, failed connections, DNS failures, deauthentication/disassociation bursts), a device list with alerts first, a timeline with one lane per device, a filterable, paged event table, and a detail pane that lists the records sharing a Zeek connection id. Files in a Zeek `files.log` are matched to ZeroDrift by SHA-256: a file whose hash is in the EMBER2024 test or challenge set gets the model's verdict (and LightGBM's), a flagged file becomes an alert on its device and a red dot on the timeline, and the "Files" table links each one to the Explorer; any other hash is "unknown" (only the hash is compared, no file is downloaded). If `files.log` has no SHA-256 column the page says how to turn it on. Wi-Fi frames are scored by the trained Wi-Fi model when `checkpoints/wifi/mlp.pt` exists and the CSV has the WPA3 Attacks Dataset's columns: frames over the model's threshold become alerts, and a card counts them by attack and compares them with the dataset's labels (see [report/wifi.md](../report/wifi.md)). A CSV without 802.11 addresses, like the dataset's, is shown in one lane for all frames. Every MAC and IP address is replaced by a keyed hash as it is read. The server makes a random secret for this each time it starts; to keep the same device names across restarts, set your own in `ZERODRIFT_LOG_SALT` before starting it. Uploads are kept in memory only and forgotten after 30 idle minutes, on "Forget this upload", or when the server stops. `python scripts/make_sample_logs.py` writes the samples for "Load sample" (a constructed Zeek sample whose downloads include one caught and one missed real challenge-set hash, plus a real WPA3 capture window, from the Wi-Fi model's test period, once the dataset is in `data/raw/wpa3/`); `/logs?sample=zeek-constructed` opens one directly. Settings are under `wifi.viewer` in `configs/config.yaml`.

  **Live router feed (opt-in).** `python -m app.web.server --syslog --router-ip 192.168.1.1` also listens for the home router's log messages (UDP syslog, port 514, `wifi.router` in the config). Only packets from the `--router-ip` addresses count; MAC and IP addresses inside the messages are hashed as they arrive (other names, such as the network's name or device host names, are shown as sent), and the last 20,000 messages are kept in memory only. On `/logs`, "Open live feed" shows them like an upload (a "Router events" card with Wi-Fi connects and disconnects, DHCP, failed logins and attack warnings), optionally refreshed every 10 s. To set it up:
  1. Find this computer's address on the home network (`ipconfig`, "IPv4 Address") and the router's ("Default Gateway").
  2. In the router's admin page, look for a remote log or syslog server setting (on many Huawei and ZTE ISP routers it is under the system or log management pages; some ISP firmware hides it for the user account). Set the server to this computer's address, port 514, and a log level that includes Wi-Fi events (informational).
  3. Start the server with `--syslog --router-ip <router address>` and allow Python through the Windows firewall on private networks when Windows asks.
  4. The event types come from the regular expressions in `wifi.router.rules`. Router firmware writes its own messages, so check them against your router's lines (each event's detail) and adjust the rules.

  Without a router: `python -m app.web.server --syslog --router-ip 127.0.0.1 --set wifi.router.port=5514`, then `python scripts/send_test_syslog.py --port 5514` sends constructed messages.

Every number on the story page is read from the committed `results/` CSVs by `app/web/site_data.py` (`python -m app.web.site_data` prints them); nothing is typed by hand. Without `results/` the explorer still works and the story page says what is missing.

Responsive at 375, 768 and 1440 px: on phones the menu button opens a full-screen menu, the result scrolls into view after a tap, controls are at least 44 px high on touch screens and the keyboard hints are hidden. Motion is turned off for readers who ask for reduced motion. A theme button (top bar) switches between the dark design and a light theme; the choice is kept in the browser, and the hero stays dark in both. Fonts (Space Grotesk, JetBrains Mono, both SIL OFL) are in `app/web/static/fonts/`, so the page needs no network. The skyline photo is an illustration, not project data; the boxes on it are real challenge files.

Keyboard on the explorer: **M** miss, **C** catch, **F** false alarm, **R** random. The API is described at `/api/docs`. LightGBM needs its saved scores (`python -m train.train_lgbm`); without them the explorer shows ZeroDrift alone.

![The story page](web/screenshot.jpg)

![The explorer with a challenge file that ZeroDrift misses](web/screenshot-explorer.jpg)
