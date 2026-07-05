---
description: Write docs/HANDOFF.md so a fresh session can resume with zero chat context
allowed-tools: Read, Write, Bash(git log:*), Bash(git status:*)
---
Recent commits: !`git log --oneline -12`
Overwrite docs/HANDOFF.md with: (1) current milestone + status, (2) what was just completed, (3) known gaps / TODOs with file paths, (4) next milestone and its likely first steps, (5) any decisions taken this session that are not yet reflected in BLUEPRINT/ADRs. Max ~60 lines. Then remind me to run /checkpoint if uncommitted work exists, and to /clear before the next milestone prompt.
