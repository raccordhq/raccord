---
description: Verify the tree and commit (conventional message)
allowed-tools: Bash(./scripts/check.sh), Bash(git add:*), Bash(git status:*), Bash(git diff:*), Bash(git commit:*), Read, Edit
---
Current status: !`git status --short`
1. Run ./scripts/check.sh. If anything fails, fix it before committing (smallest fix that keeps invariants).
2. Update docs/PROGRESS.md if the state table is stale.
3. Stage and commit with a conventional message scoped to the milestone, e.g. "feat(world): M1 event-sourced world store". One logical commit; do not push.
