#!/bin/bash
# HolyWhisper's entrypoint: runs the service as PUID:PGID with the GPU's groups, LinuxServer-style.
#
# Started with `user:` as a non-root user, it runs the command as it is (with the runtime defaults
# below) and does nothing else. As root, including `user: 0:0`, it:
#   1. takes PUID and PGID (default 65534, nobody, the image's identity before this entrypoint;
#      PGID defaults to PUID when only PUID is set);
#   2. gives the five app-owned folders to PUID:PGID when anything in them isn't. Nothing else is
#      touched, chown never follows a symlink, and a symlinked app folder is skipped;
#   3. adds the groups of /dev/dri/renderD*, /dev/dri/card* and /dev/accel/accel* (never GID 0),
#      plus HOLYWHISPER_EXTRA_GIDS (comma-separated numbers), so `group_add` isn't needed;
#   4. drops to that identity with setpriv: no capabilities left and no-new-privs, then execs the
#      command, which stays PID 1.
# As root it runs only the image's own tools by absolute path and nothing from a mounted folder.
#
# HOLYWHISPER_ENTRYPOINT_DRY_RUN=1 (tests only) prints the plan instead of changing anything. Only
# then are HOLYWHISPER_DRY_RUN_UID, _CAPEFF and _ROOT read, to stand in for id -u, the capability
# mask and the filesystem root.
set -euo pipefail
# The entrypoint's own steps use a fixed PATH; the command gets the image's (/opt/venv first).
COMMAND_PATH="${PATH:-/usr/sbin:/usr/bin:/sbin:/bin}"
PATH=/usr/sbin:/usr/bin:/sbin:/bin
export PATH

DRY_RUN="${HOLYWHISPER_ENTRYPOINT_DRY_RUN:-}"
ROOT=""
if [ -n "$DRY_RUN" ]; then
	ROOT="${HOLYWHISPER_DRY_RUN_ROOT:-}"
fi
APP_DIRS=(/app/data /app/model_cache /app/.cache /tmp/whisper /tmp/numba-cache)
# CAP_CHOWN (0), CAP_SETGID (6) and CAP_SETUID (7).
NEEDED_CAPS=$(((1 << 0) | (1 << 6) | (1 << 7)))

# The command's environment: the image's PATH, and caches in model_cache rather than in HOME. Root's
# HOME (/root) isn't writable after the drop, so HOME becomes /tmp; XDG_CACHE_HOME (torch hub, the
# Intel and CUDA kernel caches) and MPLCONFIGDIR default to where docker-compose.yml puts them.
# Each is set only when unset (HOME also when it's /root), so a value given to the container wins.
runtime_env() {
	export PATH="$COMMAND_PATH"
	if [ -z "${HOME:-}" ] || [ "$HOME" = /root ]; then
		export HOME=/tmp
	fi
	export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/app/model_cache/kernel_cache/xdg}"
	export MPLCONFIGDIR="${MPLCONFIGDIR:-/app/model_cache/kernel_cache/matplotlib}"
}

log() {
	printf '[Entrypoint] %s\n' "$*" >&2
}

current_uid() {
	if [ -n "$DRY_RUN" ] && [ -n "${HOLYWHISPER_DRY_RUN_UID:-}" ]; then
		printf '%s\n' "$HOLYWHISPER_DRY_RUN_UID"
	else
		/usr/bin/id -u
	fi
}

effective_caps() {
	if [ -n "$DRY_RUN" ] && [ -n "${HOLYWHISPER_DRY_RUN_CAPEFF:-}" ]; then
		printf '%s\n' "$HOLYWHISPER_DRY_RUN_CAPEFF"
	else
		while read -r key value; do
			[ "$key" = "CapEff:" ] && printf '%s\n' "$value" && return
		done </proc/self/status
		printf '0\n'
	fi
}

# A uid or gid: 1 to 10 digits, so the arithmetic below can't overflow.
is_number() {
	[[ "$1" =~ ^[0-9]{1,10}$ ]]
}

# Give each app folder to PUID:PGID when its owner differs; prints the folders changed.
take_app_dirs() {
	local dir path changed=()
	for dir in "${APP_DIRS[@]}"; do
		path="${ROOT}${dir}"
		if [ -L "$path" ]; then
			log "Skipping ${dir}: it's a symlink."
			continue
		fi
		[ -d "$path" ] || continue
		# Anything in it (the folder included) not already PUID:PGID, a folder its owner can't fully
		# use, or a file it can't read and write? find stops at the first one and never follows a
		# link, so a restart with nothing to change costs one quick walk.
		[ -n "$(/usr/bin/find "$path" \( ! -user "$PUID" -o ! -group "$PGID" -o \( -type d ! -perm -u+rwx \) -o \( -type f ! -perm -u+rw \) \) -print -quit)" ] || continue
		if [ -n "$DRY_RUN" ]; then
			printf 'CHOWN %s\n' "$dir"
		elif ! /usr/bin/chown -R -P -h "${PUID}:${PGID}" "$path"; then
			log "Could not give ${dir} to ${PUID}:${PGID} (NFS root_squash, SMB or read-only?); carrying on."
			continue
		else
			# The owner can read and write what it now owns. chmod ignores symlinks met while recursing.
			/usr/bin/chmod -R u+rwX "$path" || log "Could not make ${dir} writable for its owner; carrying on."
		fi
		changed+=("$dir")
	done
	CHANGED="${changed[*]:-none}"
}

# The supplementary groups: the GPU and NPU nodes' groups (not 0), then HOLYWHISPER_EXTRA_GIDS.
collect_groups() {
	local node gid extra nodes seen=","
	GROUPS_LIST=""
	shopt -s nullglob
	nodes=("${ROOT}"/dev/dri/renderD* "${ROOT}"/dev/dri/card* "${ROOT}"/dev/accel/accel*)
	shopt -u nullglob
	for node in "${nodes[@]}"; do
		# Only a real device node grants its group: not a symlink, nor a regular file mounted there.
		# (A dry run's stand-in nodes are plain files; the container check uses real ones.)
		[ ! -L "$node" ] || continue
		[ -c "$node" ] || [ -n "$DRY_RUN" ] || continue
		gid=$(/usr/bin/stat -c '%g' "$node")
		if [ "$gid" = 0 ]; then
			log "Not adding GID 0 from ${node#"$ROOT"}; add it through HOLYWHISPER_EXTRA_GIDS if it's really needed."
			continue
		fi
		case "$seen" in *",${gid},"*) continue ;; esac
		seen="${seen}${gid},"
		GROUPS_LIST="${GROUPS_LIST:+${GROUPS_LIST},}${gid}"
	done
	IFS=',' read -r -a extra <<<"${HOLYWHISPER_EXTRA_GIDS:-}"
	for gid in "${extra[@]}"; do
		gid="${gid// /}"
		[ -n "$gid" ] || continue
		if ! is_number "$gid"; then
			log "HOLYWHISPER_EXTRA_GIDS must be numeric GIDs separated by commas, not '${HOLYWHISPER_EXTRA_GIDS}'."
			exit 1
		fi
		case "$seen" in *",${gid},"*) continue ;; esac
		seen="${seen}${gid},"
		GROUPS_LIST="${GROUPS_LIST:+${GROUPS_LIST},}${gid}"
	done
}

if [ "$(current_uid)" != 0 ]; then
	# Started with `user:`: no ownership change and no group handling, exactly as before.
	[ -n "$DRY_RUN" ] && printf 'EXEC %s\n' "$*" && exit 0
	runtime_env
	exec "$@"
fi

PUID="${PUID:-65534}"
PGID="${PGID:-$PUID}"
if ! is_number "$PUID" || ! is_number "$PGID"; then
	log "PUID and PGID must be numbers, not '${PUID}' and '${PGID}'."
	exit 1
fi
# Root would keep its capabilities through setpriv, so the drop wouldn't happen.
if [ "$((10#$PUID))" -eq 0 ] || [ "$((10#$PGID))" -eq 0 ]; then
	log "PUID and PGID can't be 0: the service never runs as root. Use a normal user's ID, such as 1000, or leave both out to run as nobody (65534)."
	exit 1
fi
if (((0x$(effective_caps) & NEEDED_CAPS) != NEEDED_CAPS)); then
	log "PUID/PGID need CAP_CHOWN, CAP_SETUID and CAP_SETGID; add them back, or run with user: instead."
	exit 1
fi

take_app_dirs
collect_groups
log "Running as ${PUID}:${PGID}, groups ${GROUPS_LIST:-none}; ownership given to PUID:PGID for: ${CHANGED}."

if [ -n "$GROUPS_LIST" ]; then
	GROUP_ARG=(--groups="$GROUPS_LIST")
else
	GROUP_ARG=(--clear-groups)
fi
if [ -n "$DRY_RUN" ]; then
	printf 'SETPRIV --reuid=%s --regid=%s %s -- %s\n' "$PUID" "$PGID" "${GROUP_ARG[*]}" "$*"
	exit 0
fi
runtime_env
exec /usr/bin/setpriv --reuid="$PUID" --regid="$PGID" "${GROUP_ARG[@]}" --inh-caps=-all --no-new-privs -- "$@"
