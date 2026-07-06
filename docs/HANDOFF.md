# Handoff

> Read this first in every new session. Overwritten by /handoff.

## Current milestone + status
M8 done, committed (`24e6a13`). check.sh green (ruff, mypy --strict, 472
CPU-only tests + 1 designed skip: hunyuan i2v conformance — that family is
T2V-only). Tree clean; the stray docs/Raccord.lnk from last session was
deleted. M9 has no spec yet (docs/milestones/M9.md) — stop and say so if
asked to implement it early.

## Just completed (this session)
- Multi-family backends: ComfyUIAdapter parameterized by family; template
  routing is family data (t2v_template/i2v_template in data/<family>.json,
  null i2v ⇔ supports_i2v=false). New ltx2 + hunyuan families: capability
  profiles, identity templates (ltx2.j2/hunyuan.j2), thresholds, workflow
  templates ltx2_t2v/ltx2_i2v/hunyuan_t2v.
- Conformance suite (tests/adapters/test_conformance.py) over the three
  families; wan lowering pinned byte-for-byte by golden hashes in
  tests/adapters/test_wan_regression.py.
- Reproducibility guard (adapters/registry.py): lower() refuses unpinned /
  hash-mismatched models; ComfyUIAdapter requires pins, FakeBackend takes
  them optionally (CLI wires the project registry in).
- Model registry CLI: raccord model scan/list/verify; schema v7 adds
  model_registry.source_path; sha256_file streams; drift never re-pins.
- New export layer (export→world,core; layer map updated in CLAUDE.md +
  tests/test_architecture.py): raccord export <pattern> --format
  otio|edl|fcpxml --dir <out>. Accepted takes in story order, deterministic
  media names (s04_sh02_t3_91c2.mp4), per-clip {take_id, bundle_hash,
  verdict, attempts}, labeled gaps + export_report.json, byte-identical
  repeated exports.

## Known gaps / TODOs
- Real HTTP ComfyClient still unwired (cli/backends.py raises for comfyui);
  ltx2/hunyuan workflow graphs are plausible placeholders pending
  validation against real ComfyUI node packs.
- Prop (inpaint) synthetic repairer unwired (cli/backends.py: identity +
  color only); judge unwired in SyntheticVerifier (lint/synthetic.py) and
  JudgeConfig not threaded from cli/app.py into VerdictEngine.
- Carried: intra-clip stability check (blueprint L4); L5 dashboard extras
  (take room, world browser — export now exists); character-color
  obligations unchecked (lint/color.py = locations); geometry/axis/style
  unchecked in fake pipeline; wardrobe/lighting_setup descriptors; registry
  capabilities column write-only; CLI take-reject path missing (feedback
  API supports it); scripts/smoke_ml.py untested without [ml].

## Next milestone: M9 (spec pending)
Blueprint remainders, likely: real HTTP ComfyClient (renders the new
families for real), intra-clip stability check, L5 dashboard/take room,
ComfyUI node pack or Python API. Read the spec against BLUEPRINT L3–L5,
then plan per /milestone.

## Session decisions not yet in BLUEPRINT/ADRs (ADR candidates)
- Identity-template segment keys (hair/eyes/…) are shared across families:
  the ladder's hardening vocabulary is family-independent by construction.
- Adapter pin guard is structural (PinnedModel protocol) so adapters never
  import world (I1); it compares hashes against the registry and never
  re-hashes files at lower time — re-hashing is model verify's job.
- Export acceptance: latest feedback on a take decides (a later reject
  rescinds an accept); the most recently accepted take per shot exports.
- Export gaps take the lower-median clip length (fallback 48 frames);
  timeline rate defaults to 24 fps because EDL needs SMPTE timecode.
- EDL/FCPXML ship via plugin packages (otio-cmx3600-adapter,
  otio-fcpx-xml-adapter) — OTIO 0.18 core only bundles otio_json.
