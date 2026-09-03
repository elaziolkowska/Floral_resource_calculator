FROM python:3.11-slim

WORKDIR /app

COPY . .

RUN apt-get update && apt-get install -y \
    gdal-bin \
    libgdal-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip

RUN pip install --no-cache-dir -r requirements-lock.txt

RUN python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3"

ENV PYTHONPATH=/app/src

EXPOSE 8866

# websocket_ping_interval/timeout: without these, a long-running
# simulation that goes quiet on the wire (worker thread busy, nothing
# sent to the browser for a while) is indistinguishable, to the browser
# or any network hop in between, from a dead connection - some
# browsers/networks will drop a silent socket after ~60s. Pinging every
# 30s keeps the connection demonstrably alive during long landscape-level
# runs, and lets the client detect and reconnect promptly if the
# connection genuinely does die, instead of the UI just sitting frozen
# with no way to tell the difference.
CMD ["voila", \
     "notebooks/FRC_voila.ipynb", \
     "--port=8866", \
     "--no-browser", \
     "--Voila.ip=0.0.0.0", \
     "--strip_sources=True", \
     "--show_tracebacks=True", \
     "--Voila.tornado_settings", "websocket_ping_interval=30", \
     "--Voila.tornado_settings", "websocket_ping_timeout=10"]