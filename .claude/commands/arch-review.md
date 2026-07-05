---
description: Read-only audit of the tree against Raccord invariants I1–I7
allowed-tools: Read, Grep, Glob, Bash(git diff:*), Bash(grep:*)
---
Audit the codebase against the INVARIANTS in CLAUDE.md. Specifically: build the actual import graph of src/raccord and check I1; locate any use of random/np.random/uuid4/time-based ids in library code (I7, I2); confirm every heavy-ML import lives in an implementation module behind a port with a Fake used in tests (I5); grep tests for GPU/network requirements (I5); check that no code mutates blobs or take rows (I3); check compiler queries world state "as of" story position (I4). Report findings as a numbered list ordered by severity, each with file:line and the minimal suggested fix. Change nothing.
