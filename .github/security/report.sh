#!/usr/bin/env bash
# The rolling issue for security-scan.yml, in two steps:
#   report.sh build   (scan job)   fold /tmp/<scan>.rc and outputs into /tmp/issue.md and /tmp/failed
#   report.sh post    (report job) write BODY_B64 / FAILED to the one rolling issue
# The report job runs in one serialized group; a push run whose commit is no longer the head of main is stale,
# and leaves the issue to the newer push's scan. post fails the run when a scan found something or couldn't run.
set -euo pipefail
title="Weekly security scan"

build() {
	# Quoted keys: shfmt rewrites a bare [pip-audit] as arithmetic, [pip - audit], and the lookup below then fails.
	declare -A out=(["pip-audit"]=/tmp/pip-audit.md ["npm-audit"]=/tmp/npm-audit.txt
		["trivy-image"]=/tmp/trivy-image.txt ["trivy-secrets"]=/tmp/trivy-secrets.txt)
	local failed=0 scan rc
	{
		echo "Scan of $(date -u +%F) ([run]($RUN_URL)), commit \`${SHA::7}\`, image \`$IMAGE\`."
		echo
		for scan in pip-audit npm-audit trivy-image trivy-secrets; do
			rc=$(cat "/tmp/$scan.rc" 2>/dev/null || echo missing)
			if [ "$rc" = "0" ]; then
				echo "- **$scan:** clean"
				continue
			fi
			failed=1
			echo "- **$scan:** findings or error (exit $rc)"
			echo
			echo '```'
			head -c 20000 "${out[$scan]}" 2>/dev/null || echo "(no output)"
			echo '```'
		done
		# A pip-audit ignore whose fix has shipped (security-scan.yml writes the note): report it even when the audit is clean.
		if [ -s /tmp/pip-audit-note.md ]; then
			failed=1
			echo
			cat /tmp/pip-audit-note.md
		fi
	} >/tmp/issue.md
	echo "$failed" >/tmp/failed
}

post() {
	local body=/tmp/issue.md failed=${FAILED:-1}
	if [ -n "${BODY_B64:-}" ]; then
		printf '%s' "$BODY_B64" | base64 -d >"$body"
	else
		echo "The scan job ended before it could build a report: $RUN_URL" >"$body"
		failed=1
	fi
	# Every run's own page gets its report, a superseded push's included.
	[ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$body" >>"$GITHUB_STEP_SUMMARY"
	if [ "$EVENT" = "push" ]; then
		local head="" try
		for try in 1 2 3; do
			head=$(git ls-remote "https://github.com/${GITHUB_REPOSITORY}.git" refs/heads/main | cut -f1) || head=""
			[ -n "$head" ] && break
			[ "$try" -lt 3 ] && sleep 10
		done
		# Unknown after three tries: report rather than drop a result that may be the newest.
		[ -n "$head" ] || echo "Couldn't read the head of main; reporting this result."
		if [ -n "$head" ] && [ "$head" != "$SHA" ]; then
			echo "main is at ${head::7} now, past ${SHA::7}: this result is stale, so the newer scan reports."
			return 0
		fi
	fi
	# Issues turned off (an explicit false): the summary is the report, and the run fails on findings.
	# A lookup that fails is not taken for "off": the issue path below runs, and fails visibly if it must.
	local issues
	issues=$(gh repo view "$GITHUB_REPOSITORY" --json hasIssuesEnabled --jq .hasIssuesEnabled) || issues="unknown"
	if [ "$issues" = "false" ]; then
		echo "Issues are turned off on $GITHUB_REPOSITORY: the report is in this run's summary."
		cat "$body"
		[ "$failed" = "1" ] && return 1
		return 0
	fi
	# Open or closed: one issue across runs, reopened when findings come back.
	local issue number state
	issue=$(gh issue list --state all --search "in:title \"$title\"" --json number,title,state \
		--jq "[.[] | select(.title == \"$title\")] | sort_by(.number) | last | select(. != null) | \"\(.number) \(.state)\"")
	number=${issue%% *}
	state=${issue#* }
	cat "$body"
	if [ "$failed" = "1" ]; then
		if [ -n "$number" ]; then
			[ "$state" = "CLOSED" ] && gh issue reopen "$number"
			gh issue edit "$number" --body-file "$body"
			gh issue comment "$number" --body "Still failing on $(date -u +%F): $RUN_URL"
		else
			gh issue create --title "$title" --body-file "$body"
		fi
		return 1
	fi
	if [ -n "$number" ] && [ "$state" = "OPEN" ]; then
		gh issue comment "$number" --body "Clean on $(date -u +%F): $RUN_URL"
		gh issue close "$number"
	fi
}

case "${1:-}" in
build) build ;;
post) post ;;
*)
	echo "usage: report.sh build|post" >&2; exit 2
	;;
esac
