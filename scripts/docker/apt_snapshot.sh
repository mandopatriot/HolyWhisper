#!/usr/bin/env bash
# Pin Ubuntu's apt sources to one snapshot.ubuntu.com date, so every build resolves the same
# package versions and a live mirror that's mid-update can't break it. On 2026-12-16 five of the
# eight security.ubuntu.com servers listed python3.12 3.12.3-1ubuntu0.19 in their index while
# 404ing its .debs, and every uncached image build in CI failed.
#
# Usage: apt_snapshot.sh <YYYYMMDDTHHMMSSZ>. An empty argument leaves the sources alone.
# snapshot.ubuntu.com is served over HTTPS only (HTTP redirects there). A base image with no CA
# bundle installs ca-certificates from the snapshot itself, reaching it with the bundle bind-mounted
# at /run/ca-bootstrap.crt (the Dockerfile's ca-source stage), so nothing comes from the live archive.
set -euo pipefail

snapshot="${1:-}"
[ -n "$snapshot" ] || exit 0
if ! [[ "$snapshot" =~ ^[0-9]{8}T[0-9]{6}Z$ ]]; then
	echo "UBUNTU_SNAPSHOT must look like 20261217T000000Z, not '$snapshot'" >&2
	exit 1
fi
# The shape alone lets 20261317T000000Z through: check it's a real date and time.
iso="${snapshot:0:4}-${snapshot:4:2}-${snapshot:6:2} ${snapshot:9:2}:${snapshot:11:2}:${snapshot:13:2}"
if [ "$(date -u -d "$iso" +%Y%m%dT%H%M%SZ 2>/dev/null)" != "$snapshot" ]; then
	echo "UBUNTU_SNAPSHOT '$snapshot' isn't a real date and time" >&2
	exit 1
fi

# Every apt source file: the classic list, and each .list or deb822 .sources file in sources.list.d.
shopt -s nullglob
sources=(/etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources)
archive='https?://(archive|security)\.ubuntu\.com/ubuntu'

if ! grep -Eqs "$archive" "${sources[@]}" && grep -qs 'ports\.ubuntu\.com' "${sources[@]}"; then
	# arm64 and the other ports architectures: snapshot.ubuntu.com serves no ubuntu-ports
	# (401, checked 2026-12-17), and HolyWhisper's images are built for amd64 only.
	echo "snapshot.ubuntu.com has no ubuntu-ports snapshots; build with UBUNTU_SNAPSHOT= (empty) on this architecture" >&2
	exit 1
fi

changed=0
for f in "${sources[@]}"; do
	[ -f "$f" ] || continue
	if grep -Eq "$archive" "$f"; then
		sed -i -E "s#${archive}/?#https://snapshot.ubuntu.com/ubuntu/${snapshot}/#g" "$f"
		changed=1
	fi
done
[ "$changed" = 1 ] || {
	echo "No Ubuntu archive source found to pin" >&2
	exit 1
}

# snapshot.ubuntu.com answers 502 or 503 for stretches of several minutes (seen in CI on
# 2026-12-17, three times in one day). Retry each download up to 10 times with exponential
# backoff capped at two minutes, about 8 minutes in all, for every apt call from here on: this
# file stays in the image, so later stages built on it retry too.
cat >/etc/apt/apt.conf.d/80snapshot-retries <<'APT'
Acquire::Retries "10";
Acquire::Retries::Delay "true";
Acquire::Retries::Delay::Maximum "120";
APT

if ! [ -s /etc/ssl/certs/ca-certificates.crt ]; then
	bootstrap=/run/ca-bootstrap.crt
	[ -s "$bootstrap" ] || {
		echo "This base has no CA bundle: mount one at $bootstrap to reach the snapshot over HTTPS" >&2
		exit 1
	}
	apt-get -o Acquire::https::CaInfo="$bootstrap" update
	apt-get -o Acquire::https::CaInfo="$bootstrap" install -y --no-install-recommends ca-certificates
	rm -rf /var/lib/apt/lists/*
fi
echo "apt pinned to snapshot ${snapshot}"
