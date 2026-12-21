#!/bin/sh
# Fail if the tree contains private addresses, home paths, usernames or tokens.
# Run before every push to the public repo. Prints "clean" on success; any
# match, any file that cannot be scanned and an empty scan is a failure.
# LEAK_SCAN_ROOT overrides the tree (default: this repo).
# LEAK_SCAN_EXTRA overrides the file with extra private terms (hostnames,
# names), one regex per line, which is kept outside the repo.
set -u
ROOT="${LEAK_SCAN_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
EXTRA="${LEAK_SCAN_EXTRA:-$HOME/.config/cu-local/leak-terms}"
case "$EXTRA" in /*) ;; *) EXTRA="$PWD/$EXTRA" ;; esac
cd "$ROOT" || exit 2

PATTERNS='(^|[^0-9.])10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}
(^|[^0-9.])172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}
(^|[^0-9.])192\.168\.[0-9]{1,3}\.[0-9]{1,3}
(^|[^0-9.])100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}
/home/[a-z]
/Users/[A-Za-z]
\.ts\.net
gh[pousr]_[A-Za-z0-9]{20,}
github_pat_[A-Za-z0-9_]{20,}
sk-(proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}
hf_[A-Za-z0-9]{20,}
AKIA[0-9A-Z]{16}
xox[baprs]-[A-Za-z0-9-]{10,}
-----BEGIN [A-Z ]*PRIVATE KEY'

PAT=$(mktemp); LIST=$(mktemp); OUT=$(mktemp)
trap 'rm -f "$PAT" "$LIST" "$OUT"' EXIT
printf '%s\n' "$PATTERNS" > "$PAT"
if [ -e "$EXTRA" ] || [ -n "${LEAK_SCAN_EXTRA:-}" ]; then
  # Terms that cannot be applied must not end in "clean". A CR at the end of a
  # line, from a Windows editor, would become part of the term.
  if ! tr -d '\r' < "$EXTRA" > "$OUT"; then
    echo "leak-scan: cannot read the private terms in $EXTRA" >&2
    exit 2
  fi
  grep -v '^[[:space:]]*$' "$OUT" >> "$PAT"
else
  echo "leak-scan: no private terms in $EXTRA, so only the built-in patterns are checked" >&2
fi

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git ls-files -z --cached --others --exclude-standard -- . ':(exclude,literal)scripts/leak-scan.sh' > "$LIST" || exit 2
else
  find . -type f -not -path './.git/*' -not -path './scripts/leak-scan.sh' -print0 > "$LIST" || exit 2
fi

if ! [ -s "$LIST" ]; then
  echo "leak-scan: found no files to scan in $ROOT" >&2
  exit 2
fi

# grep exit status: 0 match, 1 no match, 2 error. Treat errors as failures.
# The scanner itself is excluded (it contains the patterns).
xargs -0 grep -lIiE -f "$PAT" -- < "$LIST" > "$OUT" 2>&1
rc=$?
if [ -s "$OUT" ]; then
  cat "$OUT"
  echo "LEAK: scan findings in the files above" >&2
  exit 1
fi
if [ "$rc" -gt 1 ] && [ "$rc" -ne 123 ]; then
  echo "leak-scan: grep failed (exit $rc); refusing to report clean" >&2
  exit 2
fi
echo clean
