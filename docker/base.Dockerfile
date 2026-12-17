# Prebuilt base images, rebuilt weekly by .github/workflows/base-images.yml and published as
# ghcr.io/mandopatriot/holywhisper-base:<flavour>-<snapshot> (see docs/BASE_IMAGES.md).
# They hold everything that comes from apt or is compiled from source, so the app images start
# FROM them and a normal build fetches no Ubuntu packages.
#
# Targets (one image each):
#   ffmpeg         FFmpeg built from its signed release tarball, /usr/local only (FROM scratch)
#   os             the runtime base, flattened, plus the shared runtime packages and /opt/venv
#   os-cuda        os plus the CUDA runtime libraries
#   os-intel       os plus the Intel GPU/NPU runtime
#   os-intel-cuda  os-intel plus the CUDA runtime libraries
# RUNTIME_BASE picks plain Ubuntu (os, os-cuda) or the OpenVINO runtime (os-intel, os-intel-cuda).
# The install steps bind-mount scripts/docker at /usr/local/build, where the app Dockerfile copies
# it, because the install scripts call their helpers (prune_os_docs.sh) by that path.

# Ubuntu packages come from this snapshot.ubuntu.com date (scripts/docker/apt_snapshot.sh); the
# weekly job passes that day's date. Empty: the live archive, which the job uses only as its
# fallback and then also passes APT_SOURCE=archive, so the labels stay true.
ARG UBUNTU_SNAPSHOT=20261217T000000Z
# Which runtime base the os targets start from: one of the two named stages below, whose FROM
# pins Dependabot keeps current.
ARG RUNTIME_BASE=ubuntu-runtime
# Recorded as image labels: where the packages came from (snapshot or archive) and which date.
ARG APT_SOURCE=snapshot

# The CA bundle a base without one reaches snapshot.ubuntu.com with. Bind-mounted, never copied.
FROM alpine:3.24@sha256:f59abe656b692d901e184be3445e084786602108599d2a51d229c0f5a48c71bf AS ca-source

# The two runtime bases, as stages so Dependabot sees and updates their digests.
FROM ubuntu:24.10@sha256:cdf755952ed117f6126ff4e65810bf93767d4c38f5c7185b50ec1f1078b464cc AS ubuntu-runtime
FROM openvino/ubuntu24_runtime:2026.5.1@sha256:10c6bdf111559f1022c50e1cce245e33cda9364433fdddfdb1d7f971425a71b0 AS openvino-runtime

# --- ffmpeg ---------------------------------------------------------------------------------
FROM ubuntu:24.10@sha256:cdf755952ed117f6126ff4e65810bf93767d4c38f5c7185b50ec1f1078b464cc AS ffmpeg-build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
ARG UBUNTU_SNAPSHOT
COPY --chmod=755 scripts/docker/apt_snapshot.sh /usr/local/bin/apt-snapshot
RUN --mount=type=bind,from=ca-source,source=/etc/ssl/certs/ca-certificates.crt,target=/run/ca-bootstrap.crt \
  apt-snapshot "${UBUNTU_SNAPSHOT}"

ARG FFMPEG_VERSION=9.0.2
ARG FFMPEG_TARBALL=ffmpeg-${FFMPEG_VERSION}.tar.xz
ARG FFMPEG_URL=https://ffmpeg.org/releases/${FFMPEG_TARBALL}
ARG FFMPEG_SIG_URL=${FFMPEG_URL}.asc

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
  --mount=type=cache,target=/var/lib/apt,sharing=locked \
  apt-get update && \
  apt-get install -y --no-install-recommends \
  wget=* \
  gnupg=* \
  xz-utils=* \
  build-essential=* \
  nasm=* \
  pkg-config=* \
  ca-certificates=* \
  && wget --progress=dot:giga -O /tmp/ffmpeg.tar.xz "${FFMPEG_URL}" \
  && wget --progress=dot:giga -O /tmp/ffmpeg.tar.xz.asc "${FFMPEG_SIG_URL}" \
  && wget --progress=dot:giga -O /tmp/ffmpeg-devel.asc https://ffmpeg.org/ffmpeg-devel.asc \
  && gpg --batch --import /tmp/ffmpeg-devel.asc \
  && gpg --batch --status-fd 1 --verify /tmp/ffmpeg.tar.xz.asc /tmp/ffmpeg.tar.xz > /tmp/ffmpeg-gpg-status.txt \
  && grep -q "VALIDSIG FCF986EA15E6E293A5644F10B4322F04D67658D8" /tmp/ffmpeg-gpg-status.txt \
  && tar -xf /tmp/ffmpeg.tar.xz -C /tmp

WORKDIR /tmp/ffmpeg-${FFMPEG_VERSION}
RUN ./configure --prefix=/usr/local --disable-debug --disable-doc --disable-static --enable-shared --enable-pic \
  && make -j"$(nproc)" \
  && make install \
  && ldconfig \
  && ffmpeg -version \
  && ffprobe -version \
  && rm -rf /tmp/ffmpeg* /root/.gnupg

FROM scratch AS ffmpeg
ARG UBUNTU_SNAPSHOT
ARG APT_SOURCE
ARG FFMPEG_VERSION=9.0.2
COPY --from=ffmpeg-build /usr/local/bin/ff* /usr/local/bin/
COPY --from=ffmpeg-build /usr/local/lib/libav* /usr/local/lib/libsw* /usr/local/lib/
COPY --from=ffmpeg-build /usr/local/include/libav* /usr/local/include/libsw* /usr/local/include/
LABEL org.opencontainers.image.title="holywhisper-base ffmpeg" \
  org.opencontainers.image.version="${FFMPEG_VERSION}" \
  holywhisper.apt-source="${APT_SOURCE}" \
  holywhisper.snapshot="${UBUNTU_SNAPSHOT}"

# --- os ---------------------------------------------------------------------------------------
# The runtime base, pinned to the snapshot and flattened. The OpenVINO runtime image copies its
# installer tarball into one layer and deletes it in a later one, so ~143MB of it would ship;
# flattening (top-level directories copied into scratch) keeps the files, not the dead layers.
# Its environment doesn't survive the copy, so it's restated below (on plain Ubuntu it points at
# nothing).
FROM ${RUNTIME_BASE} AS os-unflattened
USER root
ENV DEBIAN_FRONTEND=noninteractive
ARG UBUNTU_SNAPSHOT
COPY --chmod=755 scripts/docker/apt_snapshot.sh /usr/local/bin/apt-snapshot
RUN --mount=type=bind,from=ca-source,source=/etc/ssl/certs/ca-certificates.crt,target=/run/ca-bootstrap.crt \
  apt-snapshot "${UBUNTU_SNAPSHOT}" && rm /usr/local/bin/apt-snapshot
# The pin changes where apt looks, not what's installed. Upgrading the base's own packages from the
# same snapshot brings in that week's Ubuntu security fixes, before the purge and the flatten.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
  --mount=type=cache,target=/var/lib/apt,sharing=locked \
  apt-get update && \
  apt-get upgrade -y --with-new-pkgs --no-install-recommends -o Dpkg::Options::=--force-confold
# The OpenVINO base's python3-pip pulls in setuptools, wheel and pkg_resources with known CVEs;
# nothing uses them (every pip call runs /opt/venv's pip). Purged before the flatten.
RUN rm -rf /opt/intel/openvino/samples /opt/intel/openvino/docs \
  && for p in python3-pip python3-wheel python3-setuptools python3-pkg-resources; do \
    if dpkg -s "$p" >/dev/null 2>&1; then dpkg --purge "$p"; fi; \
  done \
  && mkdir /merged-usr-links \
  && for d in bin lib lib64 sbin; do if [ -L "/$d" ]; then cp -P "/$d" /merged-usr-links/; fi; done
USER nobody

FROM scratch AS os
COPY --from=os-unflattened /usr /usr
COPY --from=os-unflattened /etc /etc
COPY --from=os-unflattened /opt /opt
COPY --from=os-unflattened /var /var
COPY --from=os-unflattened /home /home
COPY --from=os-unflattened /root /root
COPY --from=os-unflattened /merged-usr-links/ /
SHELL ["/usr/bin/bash", "-o", "pipefail", "-c"]
RUN mkdir -p /tmp /run /srv /mnt /media /boot && chmod 1777 /tmp
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV INTEL_OPENVINO_DIR=/opt/intel/openvino \
  InferenceEngine_DIR=/opt/intel/openvino/runtime/cmake \
  ngraph_DIR=/opt/intel/openvino/runtime/cmake \
  OpenVINO_DIR=/opt/intel/openvino/runtime/cmake \
  TBB_DIR=/opt/intel/openvino/runtime/3rdparty/tbb/cmake \
  PYTHONPATH=/opt/intel/openvino/python:/opt/intel/openvino/python/python3 \
  PKG_CONFIG_PATH=/opt/intel/openvino/runtime/lib/intel64/pkgconfig \
  LIBVA_DRIVER_NAME=iHD \
  GST_VAAPI_ALL_DRIVERS=1 \
  LIBVA_DRIVERS_PATH=/usr/lib/x86_64-linux-gnu/dri
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
USER root
ENV DEBIAN_FRONTEND=noninteractive
# The system OpenCL ICD loader first, so it wins over any vendor package's libOpenCL.so.1.
ENV LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/lib/wsl/lib:/opt/intel/openvino/runtime/lib/intel64:/opt/intel/openvino/runtime/3rdparty/tbb/lib:/opt/intel/openvino/runtime/3rdparty/omp/lib

# Shared runtime tools only. The wheel toolchain (build-essential, python3-dev) stays out: the app's
# deps stages install and purge it within one RUN, so its bytes never reach a layer.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
  --mount=type=cache,target=/var/lib/apt,sharing=locked \
  apt-get update && \
  apt-get install -y --no-install-recommends \
  wget=* \
  gnupg=* \
  patchelf=* \
  ca-certificates=* \
  python3=* \
  python3-venv=*

# The OpenVINO base ships /opt/venv; plain Ubuntu doesn't. Both land dependencies in the same place.
RUN [ -d /opt/venv ] || python3 -m venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv
ARG UBUNTU_SNAPSHOT
ARG APT_SOURCE
LABEL holywhisper.apt-source="${APT_SOURCE}" \
  holywhisper.snapshot="${UBUNTU_SNAPSHOT}"
USER nobody

FROM os AS os-cuda
USER root
WORKDIR /tmp
RUN --mount=type=bind,source=scripts/docker,target=/usr/local/build \
  --mount=type=cache,target=/var/cache/apt,sharing=locked \
  --mount=type=cache,target=/var/lib/apt,sharing=locked \
  /usr/local/build/install_cuda.sh && /usr/local/build/prune_cuda.sh
# CTranslate2 4.8.x dlopen()s libcublas.so.12 while torch ships cu13, so both majors must resolve.
ENV LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/usr/local/cuda-12.9/targets/x86_64-linux/lib:/usr/local/cuda-13.3/targets/x86_64-linux/lib
USER nobody

FROM os AS os-intel
USER root
WORKDIR /tmp
RUN --mount=type=bind,source=scripts/docker,target=/usr/local/build \
  --mount=type=cache,target=/var/cache/apt,sharing=locked \
  --mount=type=cache,target=/var/lib/apt,sharing=locked \
  /usr/local/build/install_intel.sh
USER nobody

FROM os-intel AS os-intel-cuda
USER root
WORKDIR /tmp
RUN --mount=type=bind,source=scripts/docker,target=/usr/local/build \
  --mount=type=cache,target=/var/cache/apt,sharing=locked \
  --mount=type=cache,target=/var/lib/apt,sharing=locked \
  /usr/local/build/install_cuda.sh && /usr/local/build/prune_cuda.sh
ENV LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/usr/local/cuda-12.9/targets/x86_64-linux/lib:/usr/local/cuda-13.3/targets/x86_64-linux/lib
USER nobody
