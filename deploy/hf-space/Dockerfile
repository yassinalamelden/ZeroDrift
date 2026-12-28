# The ZeroDrift live demo as a Hugging Face Space (Docker SDK).
# The folder this builds from is made by `python -m scripts.build_space`; see deploy/hf-space/HOWTO.md.
FROM python:3.11-slim

# git: thrember (the EMBER2024 feature extractor) is installed from its repository
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user
ENV HOME=/home/user MPLCONFIGDIR=/tmp/matplotlib PYTHONUNBUFFERED=1

EXPOSE 7860
CMD ["python", "-m", "app.web.server", "--host", "0.0.0.0", "--port", "7860"]
