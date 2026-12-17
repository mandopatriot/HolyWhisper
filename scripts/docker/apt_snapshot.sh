#!/usr/bin/env bash
# Pin Ubuntu's apt sources to one snapshot.ubuntu.com date, so every build resolves the same
# package versions and a live mirror that's mid-update can't break it. On 2026-12-16 five of the
# eight security.ubuntu.com servers listed python3.12 3.12.3-1ubuntu0.19 in their index while
# 404ing its .debs, and every uncached image build in CI failed.
#
# Usage: apt_snapshot.sh <YYYYMMDDTHHMMSSZ>. An empty argument leaves the sources alone.
# snapshot.ubuntu.com is served over HTTPS (HTTP redirects there), so CA certificates are
# installed first, from the live archive, when the base image has none.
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

if ! grep -Eqs 'https?://(archive|security)\.ubuntu\.com/ubuntu' /etc/apt/sources.list.d/ubuntu.sources /etc/apt/sources.list &&
	grep -qs 'ports\.ubuntu\.com' /etc/apt/sources.list.d/ubuntu.sources /etc/apt/sources.list; then
	# arm64 and the other ports architectures: snapshot.ubuntu.com serves no ubuntu-ports
	# (401, checked 2026-12-17), and HolyWhisper's images are built for amd64 only.
	echo "snapshot.ubuntu.com has no ubuntu-ports snapshots; build with UBUNTU_SNAPSHOT= (empty) on this architecture" >&2
	exit 1
fi

if ! [ -s /etc/ssl/certs/ca-certificates.crt ]; then
	apt-get update -o Acquire::Retries=3
	apt-get install -y --no-install-recommends ca-certificates
	rm -rf /var/lib/apt/lists/*
fi

changed=0
for f in /etc/apt/sources.list.d/ubuntu.sources /etc/apt/sources.list; do
	[ -f "$f" ] || continue
	if grep -Eq 'https?://(archive|security)\.ubuntu\.com/ubuntu' "$f"; then
		sed -i -E "s#https?://(archive|security)\.ubuntu\.com/ubuntu/?#https://snapshot.ubuntu.com/ubuntu/${snapshot}/#g" "$f"
		changed=1
	fi
done
[ "$changed" = 1 ] || {
	echo "No Ubuntu archive source found to pin" >&2
	exit 1
}
echo "apt pinned to snapshot ${snapshot}"
