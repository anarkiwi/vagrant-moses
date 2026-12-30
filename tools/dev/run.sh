#!/bin/sh
# Run a command in the dev image with this checkout at /w, as the calling user.
#   tools/dev/run.sh build                 build the native core into src/vagrant_moses
#   tools/dev/run.sh pytest -n 32 tests/x  any command
# DEV_MOUNTS="/abs/a /abs/b" mounts each read-only at its own path (checkouts a tool reads).
set -e
root="$(cd "$(dirname "$0")/../.." && pwd)"
tag="${VAGRANT_MOSES_DEV_IMAGE:-vagrant-moses-dev:$(sha256sum "$root/pyproject.toml" "$root/tools/dev/Dockerfile" | sha256sum | cut -c1-12)}"
docker image inspect "$tag" >/dev/null 2>&1 || docker build -q -t "$tag" -f "$root/tools/dev/Dockerfile" "$root" >/dev/null
case "$1" in build|cargo) ;; *) HOME=/tmp "$root/tools/dev/c1541" -version >/dev/null ;; esac
if [ "$1" = build ]; then
  shift
  set -- sh -c 'cargo build --release --locked -p moses-py && cp target/dev/release/lib_core.so src/vagrant_moses/_core.abi3.so.new && mv -f src/vagrant_moses/_core.abi3.so.new src/vagrant_moses/_core.abi3.so'
fi
tty=; [ -t 0 ] && tty=-t
mounts=
for m in ${DEV_MOUNTS:-}; do mounts="$mounts -v $m:$m:ro"; done
exec docker run --rm -i $tty --user "$(id -u):$(id -g)" -v "$root:/w" $mounts "$tag" "$@"
