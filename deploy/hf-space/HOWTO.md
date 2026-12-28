# Hosting the live demo on Hugging Face Spaces

The public website (GitHub Pages) is static: it cannot read an uploaded log or run a model. This folder puts the full
live demo (`python -m app.web.server`: story page, Explorer with record pasting, and `/logs` with the Wi-Fi model)
online as a Hugging Face Space. A Space runs Docker with 2 CPUs and 16 GB of memory.

**Cost:** since late 2026, Docker and Gradio Spaces need a Hugging Face PRO subscription. Only static Spaces stay free,
and creating a Docker Space without PRO fails with "402 Payment Required". The same image runs on any host that runs
a container, for example Azure Container Apps.

**Free alternative for a presentation:** run `python -m app.web.server` on a laptop and share it with
`cloudflared tunnel --url http://127.0.0.1:8000`. This gives a temporary public `https://….trycloudflare.com` address
that works while the laptop runs both.

## What goes online

`python -m scripts.build_space` writes `build/hf-space/` (git-ignored, about 210 MB). It contains:
- the code (`app`, `data`, `eval`, `models`, `utils`, `configs`) and `results/`;
- the .NET metadata (`meta_*.parquet`);
- the checkpoints (`zerodrift.pt`, the Wi-Fi model);
- the saved LightGBM scores and the embedding cache;
- the two sample logs.

It does **not** contain the 4 GB of feature arrays.
- **How it still works:** every file the demo shows is already embedded in the cache.
- **What the server does without them:** `load_split()` returns `X = None`, and `load_embeddings()` uses the cache
  whatever its file date.
- **Pasted records** are embedded live, as on a laptop.

**Licences:**
- **EMBER2024:** Apache 2.0.
- **The WPA3 Attacks Dataset:** CC BY 4.0. The Space card credits both.
- **The Zeek sample:** constructed, not real traffic.

## Publish it (once)

1. Create an account at https://huggingface.co with a PRO subscription.
2. Make a token with **write** access at https://huggingface.co/settings/tokens.
3. Log in from your own terminal. Paste the token only there, never into a chat or a file in the repo:

   ```
   .venv\Scripts\hf auth login
   ```

4. Build the folder and upload it to a Space named `zerodrift`. The Space is created if it does not exist:

   ```
   .venv\Scripts\python -m scripts.build_space --upload <your-hf-username>/zerodrift
   ```

5. The Space builds itself in about 5-10 minutes. Then the demo is at
   `https://huggingface.co/spaces/<your-hf-username>/zerodrift`. The page alone is at
   `https://<your-hf-username>-zerodrift.hf.space`, and `/explorer` and `/logs` work under the same address.

6. Optional: to keep the same hashed device names across restarts, add a secret `ZERODRIFT_LOG_SALT` with any long
   random text, under Space > Settings > Variables and secrets.

## Update it

After a change on `main`, run step 4 again. The upload replaces the Space's files, and the Space rebuilds.

## Good to know

- **Sleeping.** A free Space sleeps after about 48 hours without visitors and wakes on the next visit, which takes
  about a minute. Before a presentation, open it a few minutes early.
- **No router feed.** The live router feed (`--syslog`) is off in the Space. It only makes sense on a home network.
- **Check the image locally:**

  ```
  docker build -t zerodrift-space build/hf-space
  docker run --rm -p 7860:7860 zerodrift-space
  ```

  Then open http://127.0.0.1:7860.
