ARG BASE_IMAGE=python:3.11-slim-bookworm
FROM ${BASE_IMAGE}

USER root
RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
      sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources; \
    fi \
    && timeout 180 apt-get -o Acquire::https::Timeout=30 -o Acquire::http::Timeout=30 -o Acquire::Retries=1 update \
    && timeout 180 apt-get -o Acquire::https::Timeout=30 -o Acquire::http::Timeout=30 -o Acquire::Retries=1 install -y --no-install-recommends make fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md /opt/tutorial/
COPY code /opt/tutorial/code
COPY tests /opt/tutorial/tests
RUN python -m pip install --no-cache-dir /opt/tutorial \
    'jupyterlab>=4,<5' 'jupyter-server>=2,<3'

ENV HOME=/tmp/sti-home \
    MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /workspace
USER 1000:1000

# Jupyter generates its own token; do not disable authentication or bake in secrets.
CMD ["sh", "-c", "mkdir -p \"$HOME\" && exec jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --ServerApp.root_dir=/workspace"]
