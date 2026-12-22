# 🔌 API of the Live Demo

```bash
python -m app.web.server                 # http://127.0.0.1:8000
```

Interactive docs: `http://127.0.0.1:8000/api/docs`. The server listens on this computer only, unless you pass `--host`. It has no login, so do not put it on the public internet.

Pages: `/` (story), `/explorer`, `/logs`, `/report.pdf`.

## Files and scores

| Method | Endpoint | Parameters | Returns |
|---|---|---|---|
| GET | `/api/info` | | Run, file type, threshold, file counts, main results |
| GET | `/api/site` | | Every number of the story page |
| GET | `/api/samples` | `kind`, `seed` | A short list of real files. The same seed gives the same list |
| GET | `/api/file/{split}/{row}` | `split`: `test` or `challenge` | One file with its full explanation |
| GET | `/api/random` | `split`, `kind` | One random file, same fields |
| GET | `/api/search` | `q` | Files whose SHA-256 starts with `q` (4 characters or more), or whose family is `q` |
| GET | `/api/whatif` | `fpr` (0.001 to 0.2), optional `split` and `row` | Threshold and detection at another false-alarm rate |
| GET | `/api/map` | | The UMAP map |
| POST | `/api/record` | JSON body `{"text": "<one EMBER2024 record>"}` | The score of that record |

`kind` is one of `any file`, `malware`, `clean files`, `caught malware`, `missed malware`, `false alarms`.

**Fields of a file**

| Field | Meaning |
|---|---|
| `probability`, `logit` | The score. `probability` is the sigmoid of `logit` |
| `threshold`, `flagged` | The saved threshold as a probability, and the decision |
| `truth`, `outcome` | `1` = malware. Outcome: `caught`, `missed`, `false alarm` or `correct` |
| `neighbours` | The 8 nearest training files: similarity, label, family, week, start of the SHA-256 |
| `lgbm` | LightGBM's score and decision, when its saved scores exist |
| `antivirus` | Challenge files only: engines that detect it today, and whether it is signed |

```bash
curl "http://127.0.0.1:8000/api/whatif?fpr=0.02&split=challenge&row=73"
```

```json
{
  "fpr": 0.02,
  "threshold": 0.6889644296537786,
  "test_tpr": 0.9586666666666667,
  "test_fpr": 0.023403331886622376,
  "challenge_detection": 0.7937273823884198,
  "file_flagged": true
}
```

## Network logs

| Method | Endpoint | Returns |
|---|---|---|
| POST | `/api/logs` | Upload one or more logs (form field `files`). Returns the upload's `id` |
| GET | `/api/logs/samples` | The sample logs on this computer |
| POST | `/api/logs/samples/{name}` | Opens a sample as an upload |
| GET | `/api/logs/{id}/summary` | The summary cards |
| GET | `/api/logs/{id}/timeline` | Events and alerts over time, per device |
| GET | `/api/logs/{id}/events` | The event table, filtered and paged |
| GET | `/api/logs/{id}/files` | Files in a Zeek `files.log`, with ZeroDrift's verdict for known hashes |
| DELETE | `/api/logs/{id}` | Forgets the upload |
| GET | `/api/logs/live/status` | Whether the router feed is on |
| POST | `/api/logs/live` | Opens the router feed as an upload |

`events` accepts `device`, `protocol`, `event_type`, `log`, `conn` (a Zeek connection id), `alert`, `q`, `start`, `end`, `offset` and `limit` (up to 500).

```bash
curl -F "files=@conn.log" -F "files=@dns.log" http://127.0.0.1:8000/api/logs
```

**Accepted:** Zeek logs (TSV or JSON lines) and Wireshark CSVs of 802.11 frames. Up to 10 files and 50 MB per upload.
**Kept:** in memory only, at most 3 uploads, for 30 idle minutes. MAC and IP addresses are hashed as they are read.

## Errors

| Code | Meaning |
|---|---|
| 400 | A value or file could not be read. `detail` says why |
| 404 | Unknown split, upload or sample, or the router feed is off |
| 413 | The upload is over 50 MB |
| 422 | A parameter is missing or has the wrong type |
| 503 | `/api/site` only: the `results/` files are missing |
