#!/usr/bin/env bash
# Fold the scan results into one rolling issue (security-scan.yml). Reads /tmp/<scan>.rc and its output file.
# Fails the run when any scan found something or couldn't run, so the Actions tab shows it too.
set -euo pipefail
title="Weekly security scan"
declare -A OUT=([pip-audit]=/tmp/pip-audit.md [npm-audit]=/tmp/npm-audit.txt [trivy-image]=/tmp/trivy-image.txt [trivy-secrets]=/tmp/trivy-secrets.txt)
body=/tmp/issue.md
failed=0
{
  echo "Scan of $(date -u +%F) ([run]($RUN_URL)), image \`$IMAGE\`."
  echo
  for scan in pip-audit npm-audit trivy-image trivy-secrets; do
    rc=$(cat "/tmp/$scan.rc" 2>/dev/null || echo missing)
    if [ "$rc" = "0" ]; then
      echo "- **$scan:** clean"
    else
      failed=1
      echo "- **$scan:** findings or error (exit $rc)"
      echo
      echo '```'
      head -c 20000 "${OUT[$scan]}" 2>/dev/null || echo "(no output)"
      echo '```'
    fi
  done
} > "$body"
number=$(gh issue list --state open --search "in:title \"$title\"" --json number,title --jq ".[] | select(.title == \"$title\") | .number" | head -1)
if [ "$failed" = "1" ]; then
  if [ -n "$number" ]; then
    gh issue edit "$number" --body-file "$body"
    gh issue comment "$number" --body "Still failing on $(date -u +%F): $RUN_URL"
  else
    gh issue create --title "$title" --body-file "$body"
  fi
  cat "$body"
  exit 1
fi
if [ -n "$number" ]; then
  gh issue comment "$number" --body "Clean on $(date -u +%F): $RUN_URL"
  gh issue close "$number"
fi
cat "$body"
