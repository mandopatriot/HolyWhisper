#!/usr/bin/env bash
# Prove the image's entrypoint drops privileges as documented, against a built image.
# Usage: check_entrypoint_privileges.sh <image>. Needs docker only: files that must belong to another
# group or to root are set up through the image itself, as root, with no shell.
#
# Each case starts a container and reads /proc/1/status inside it: PID 1 is the command the
# entrypoint exec'd, so its Uid, Gid, Groups, CapEff and NoNewPrivs are the service's own.
set -euo pipefail

image="${1:?usage: check_entrypoint_privileges.sh <image>}"
work=$(mktemp -d)
failures=0
containers=()
cleanup() {
	[ "${#containers[@]}" -eq 0 ] || docker rm -f "${containers[@]}" >/dev/null 2>&1 || true
	rm -rf "$work" 2>/dev/null || true
}
trap cleanup EXIT

fail() {
	echo "::error::$*"
	failures=$((failures + 1))
}

# as_root <tool> <args...>: one image tool run as root on files in $work (mounted at the same path).
as_root() {
	local tool="$1"
	shift
	docker run --rm --user 0:0 -v "$work:$work" --entrypoint "/usr/bin/$tool" "$image" "$@"
}

# start <name> <docker run options...>: runs `sleep 300` through the entrypoint, waits for it.
start() {
	local name="$1"
	shift
	docker run -d --name "$name" "$@" "$image" sleep 300 >/dev/null
	containers+=("$name")
	sleep 2
}

field() {
	docker exec "$1" awk -v key="$2:" '$1 == key { $1 = ""; sub(/^ /, ""); print; exit }' /proc/1/status
}

expect_identity() {
	local name="$1" uid="$2" gid="$3"
	[ "$(field "$name" Uid | awk '{print $1}')" = "$uid" ] || fail "$name: uid $(field "$name" Uid), expected $uid"
	[ "$(field "$name" Gid | awk '{print $1}')" = "$gid" ] || fail "$name: gid $(field "$name" Gid), expected $gid"
	[ "$(field "$name" CapEff)" = "0000000000000000" ] || fail "$name: effective capabilities $(field "$name" CapEff)"
	[ "$(field "$name" NoNewPrivs)" = "1" ] || fail "$name: NoNewPrivs $(field "$name" NoNewPrivs)"
}

image_owner=$(docker run --rm --user 0:0 --entrypoint /usr/bin/stat "$image" -c '%u:%g' /app/data)

# (a) Plain run: the real server, as nobody, with no capabilities and no-new-privs.
docker run -d --name ep-default "$image" >/dev/null
containers+=(ep-default)
sleep 5
expect_identity ep-default 65534 65534
cmdline=$(docker exec ep-default cat /proc/1/cmdline | tr '\0' ' ')
[[ "$cmdline" == *holywhisper.py* ]] || fail "ep-default: PID 1 is '$cmdline', not the server"

# (b) PUID/PGID: that identity, and the app folders handed over.
start ep-puid -e PUID=1000 -e PGID=1000
expect_identity ep-puid 1000 1000
[ "$(docker exec ep-puid stat -c '%u:%g' /app/data)" = "1000:1000" ] || fail "ep-puid: /app/data not given to 1000:1000"
environ=$(docker exec --user 1000:1000 ep-puid cat /proc/1/environ | tr '\0' '\n')
grep -qx "HOME=/tmp" <<<"$environ" || fail "ep-puid: HOME isn't /tmp"
grep -qx "XDG_CACHE_HOME=/app/model_cache/kernel_cache/xdg" <<<"$environ" || fail "ep-puid: XDG_CACHE_HOME isn't in model_cache"

# (c) user: is left alone: its identity, and no ownership change.
docker run -d --name ep-user --user 1234:1234 "$image" sleep 300 >/dev/null
containers+=(ep-user)
sleep 2
[ "$(field ep-user Uid | awk '{print $1}')" = "1234" ] || fail "ep-user: uid $(field ep-user Uid)"
[ "$(docker exec ep-user stat -c '%u:%g' /app/data)" = "$image_owner" ] || fail "ep-user: /app/data owner changed"

# (d, e) The GPU node's group is added, GID 0 never is, and HOLYWHISPER_EXTRA_GIDS adds more.
# Real character devices (null's numbers), made through the image; a regular file mounted as card1
# must not grant its group.
as_root mknod "$work/renderD128" c 1 3
as_root mknod "$work/card0" c 1 3
as_root chgrp 4242 "$work/renderD128"
touch "$work/card1"
as_root chgrp 4545 "$work/card1"
start ep-groups -e PUID=1000 -e HOLYWHISPER_EXTRA_GIDS=4343 \
	-v "$work/renderD128:/dev/dri/renderD128" -v "$work/card0:/dev/dri/card0" -v "$work/card1:/dev/dri/card1"
groups=" $(field ep-groups Groups) "
[[ "$groups" == *" 4242 "* ]] || fail "ep-groups: render group 4242 missing from '$groups'"
[[ "$groups" == *" 4343 "* ]] || fail "ep-groups: extra group 4343 missing from '$groups'"
[[ "$groups" != *" 0 "* ]] || fail "ep-groups: GID 0 was added: '$groups'"
[[ "$groups" != *" 4545 "* ]] || fail "ep-groups: a regular file's group 4545 was added: '$groups'"

# (f) Without the capabilities it needs, PUID stops the start with the fix.
if output=$(docker run --rm --cap-drop ALL -e PUID=1000 "$image" true 2>&1); then
	fail "ep-nocaps: started without CAP_CHOWN/SETUID/SETGID"
fi
grep -q "PUID/PGID need CAP_CHOWN" <<<"$output" || fail "ep-nocaps: no explanation in '$output'"

# PUID=0 is refused: root would keep its capabilities.
if output=$(docker run --rm -e PUID=0 "$image" true 2>&1); then
	fail "ep-root: PUID=0 started"
fi
grep -q "can't be 0" <<<"$output" || fail "ep-root: no explanation in '$output'"

# A mounted folder its owner can't write (root's, 0555) is handed over writable.
mkdir "$work/readonly"
as_root chown 0:0 "$work/readonly"
as_root chmod 0555 "$work/readonly"
start ep-mode -e PUID=1000 -v "$work/readonly:/app/data"
[ "$(docker exec ep-mode stat -c '%u %A' /app/data)" = "1000 drwxr-xr-x" ] || fail "ep-mode: /app/data is $(docker exec ep-mode stat -c '%u %A' /app/data)"

# (g) A symlink in a mounted folder: the link is chowned, its target never is.
# The folder is root's, so it's really handed over (whoever runs this); a root 0500 folder mounted
# outside it, behind a link, must keep its owner and mode through both chown and chmod.
mkdir "$work/data" "$work/outside"
ln -s /etc/passwd "$work/data/link"
ln -s /etc "$work/data/dirlink"
ln -s /mnt/outside "$work/data/outlink"
as_root chown -h 0:0 "$work/data" "$work/data/link" "$work/data/dirlink" "$work/data/outlink" "$work/outside"
as_root chmod 0500 "$work/outside"
start ep-link -e PUID=1000 -v "$work/data:/app/data" -v "$work/outside:/mnt/outside"
[ "$(docker exec ep-link stat -c '%u:%g' /app/data)" = "1000:1000" ] || fail "ep-link: /app/data wasn't handed over"
[ "$(docker exec ep-link stat -c '%u %a' /mnt/outside)" = "0 500" ] || fail "ep-link: chown or chmod went through a link to /mnt/outside"
[ "$(docker exec ep-link stat -c '%u' /etc/passwd)" = "0" ] || fail "ep-link: /etc/passwd's owner changed"
[ "$(docker exec ep-link stat -c '%u' /app/data/link)" = "1000" ] || fail "ep-link: the link itself wasn't chowned"
# A link to a folder isn't descended into either: /etc and what's in it keep root.
[ "$(docker exec ep-link stat -c '%u' /etc /etc/hostname /etc/group | sort -u)" = "0" ] || fail "ep-link: chown went through a folder link"

# (h) A read-only root filesystem: the service's folders resolve with only its own mounts writable.
mkdir "$work/ro-data" "$work/ro-cache"
output=$(docker run --rm --read-only --tmpfs /tmp/whisper:size=64M,mode=1777 -e PUID=1000 \
	-v "$work/ro-data:/app/data" -v "$work/ro-cache:/app/model_cache" "$image" python3 -c "import modules.core.config" 2>&1) ||
	fail "ep-readonly: $output"

if [ "$failures" -gt 0 ]; then
	echo "$failures entrypoint check(s) failed"
	exit 1
fi
echo "Entrypoint privilege checks passed: plain, PUID/PGID, user:, groups, no caps, PUID=0, symlinks, read-only root."

# The same CI step checks UVR's real out-of-space path in the built image: the unit tests mock audio-separator.
"$(dirname "$0")/check_uvr_export_failure.sh" "$image"
