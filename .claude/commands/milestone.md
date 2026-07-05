---
description: Implement a Raccord milestone spec end-to-end (plan → TDD → verify)
argument-hint: [milestone-id e.g. M2]
---
Implement milestone $ARGUMENTS.
1. Read docs/HANDOFF.md, CLAUDE.md, docs/BLUEPRINT.md, docs/milestones/$ARGUMENTS.md. If the spec file is missing, stop and say so.
2. Restate the milestone's acceptance criteria; write a short implementation plan (files to create/change, in dependency order) and show it before coding.
3. Work in small increments: for each increment write/extend tests first, implement, run scripts/check.sh, fix until green. Respect every INVARIANT in CLAUDE.md — especially I5: real ML models only behind ports with Fakes in tests.
4. When all acceptance criteria pass, update docs/PROGRESS.md ($ARGUMENTS → done, date, notes) and print a summary of what exists now and what is deferred.
Do not modify docs/BLUEPRINT.md. If the spec conflicts with the blueprint, flag it and ask.
