# Headless VICE 3.10 (x64sc) for any x86-64 or arm64 host, for tools/vice_*.py --image.
FROM ubuntu:24.04 AS build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        bison build-essential ca-certificates curl dos2unix file flex pkg-config texinfo xa65 zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
ARG VICE_SHA256=8e5bac18cbcb9f192380ad3ef881f8790f5b75c41d7b3da65d831985d864d6d1
RUN curl -fsSL -o /vice.tar.gz \
        https://sourceforge.net/projects/vice-emu/files/releases/vice-3.10.tar.gz/download \
    && echo "$VICE_SHA256  /vice.tar.gz" | sha256sum -c - \
    && tar xzf /vice.tar.gz -C / && rm /vice.tar.gz
WORKDIR /vice-3.10
# log.c leaves the uncoloured text NULL when stdout is not a terminal and no log file is open.
RUN sed -i 's/if ((log_to_file) || (!log_colorize)) {/{/' src/log.c
RUN ./configure --enable-headlessui --disable-pdf-docs --disable-html-docs --without-pulse \
        --without-alsa --without-png --without-gif --without-flac --without-vorbis \
        --without-mpg123 --without-lame --disable-ffmpeg --disable-realdevice \
        --without-libcurl --disable-ethernet --disable-catweasel --disable-hardsid \
        --disable-parsid \
    && make -j"$(nproc)" \
    && strip src/x64sc

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 zlib1g \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /vice-3.10/src/x64sc /usr/local/bin/x64sc
COPY --from=build /vice-3.10/data /usr/local/share/vice
