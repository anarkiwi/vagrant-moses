# Dev and test environment: Rust, Python 3.12 and the dev extra's dependencies.
FROM ubuntu:24.04 AS base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates clang-format curl git python3 python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -c rustfmt,clippy
ENV PATH=/root/.cargo/bin:/venv/bin:$PATH \
    CARGO_HOME=/root/.cargo RUSTUP_HOME=/root/.rustup

FROM base AS deps
COPY pyproject.toml /deps/pyproject.toml
RUN python3 -m venv /venv && pip install --no-cache-dir --upgrade pip \
    && python3 -c "import tomllib; d = tomllib.load(open('/deps/pyproject.toml', 'rb')); \
print('\n'.join(d['project']['dependencies'] + d['project']['optional-dependencies']['dev']))" \
        > /deps/req.txt \
    && pip install --no-cache-dir -r /deps/req.txt
RUN chmod -R a+rwX /root && chmod a+x /root
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    PYTHONPATH=/w/src CARGO_TARGET_DIR=/w/target/dev HOME=/tmp
WORKDIR /w
