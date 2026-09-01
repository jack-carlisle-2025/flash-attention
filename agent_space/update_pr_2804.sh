#!/usr/bin/env bash
# Update PR #2804 (Dao-AILab/flash-attention): push the squashed commit and PATCH the body.
# Usage:  GH_TOKEN=<your token> bash agent_space/update_pr_2804.sh
# The token needs: repo write on jack-carlisle-2025/flash-attention (for the push)
# and to belong to the PR author (for editing the PR body). Never echoed.
set -euo pipefail
: "${GH_TOKEN:?set GH_TOKEN}"
# Fail fast with a clear message if the token is bad, before touching the PR.
LOGIN=$(curl -sS -H "Authorization: Bearer ${GH_TOKEN}" https://api.github.com/user \
        | python3 -c "import json,sys; print(json.load(sys.stdin).get('login',''))")
if [ -z "$LOGIN" ]; then
    echo "ERROR: token rejected by api.github.com (bad credentials). Nothing was changed." >&2
    exit 1
fi
echo "authenticated as: $LOGIN"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BODY_FILE="$REPO_DIR/agent_space/PR_BODY_2804.md"

echo "== 1/3 push the squashed commit on hd64-bwd-split-tmem (rewrites the PR branch) =="
# NB: when pushing to a URL (not a named remote), bare --force-with-lease cannot
# consult remote-tracking refs and always fails with "stale info"; pin the expected
# old SHA explicitly instead.
EXPECT=$(git -C "$REPO_DIR" rev-parse origin/hd64-bwd-split-tmem)
NEW=$(git -C "$REPO_DIR" rev-parse hd64-bwd-split-tmem)
echo "remote ${EXPECT:0:9} -> local ${NEW:0:9}"
git -C "$REPO_DIR" push \
    "https://${LOGIN}:${GH_TOKEN}@github.com/jack-carlisle-2025/flash-attention.git" \
    hd64-bwd-split-tmem \
    --force-with-lease=refs/heads/hd64-bwd-split-tmem:${EXPECT} \
    2>&1 | sed "s#${GH_TOKEN}#<token>#g"

echo "== 2/3 update PR body =="
python3 - "$BODY_FILE" <<'PY' > /tmp/pr_body.json
import json, sys
print(json.dumps({"body": open(sys.argv[1]).read()}))
PY
curl -sS -X PATCH \
    -H "Authorization: Bearer ${GH_TOKEN}" \
    -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/Dao-AILab/flash-attention/pulls/2804" \
    --data @/tmp/pr_body.json | python3 -c "
import json,sys
d=json.load(sys.stdin)
print('PATCH result:', d.get('state', d.get('message','?')), '| body starts:', (d.get('body') or '')[:60])"

echo "== 3/3 verify =="
curl -s "https://api.github.com/repos/Dao-AILab/flash-attention/pulls/2804" \
  | python3 -c "
import json,sys
d=json.load(sys.stdin)
print('head sha :', d['head']['sha'])
print('body     :', d['body'][:80].replace(chr(10),' '))
print('expect   : the local hd64-bwd-split-tmem head / the first line of PR_BODY_2804.md')"
