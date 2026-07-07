# comfyui_raccord — the ComfyUI node pack

"Raccord-as-nodes is an on-ramp, Raccord-as-pipeline is the destination"
(blueprint). The nodes are thin wrappers over [`raccord.api`](api.md) —
zero engine logic lives in the pack (architecture-tested: it may import
only `raccord.api`). Use them to compile deterministic conditioning into
your own sampler graph, verify frames inside your own workflow, and
round-trip results back into the pipeline where the orchestrator, ladder,
report, and export take over.

## Install

1. Install raccord into ComfyUI's Python environment:

   ```bash
   # from a raccord checkout
   uv pip install -e /path/to/raccord            # or: pip install raccord
   ```

2. Drop (or symlink) the `comfyui_raccord/` directory into ComfyUI's
   custom nodes:

   ```bash
   # linux/mac
   ln -s /path/to/raccord/comfyui_raccord ComfyUI/custom_nodes/comfyui_raccord
   # windows (admin or developer mode)
   mklink /D ComfyUI\custom_nodes\comfyui_raccord C:\path\to\raccord\comfyui_raccord
   ```

3. Restart ComfyUI. The nodes appear under the **raccord** category.

The pack imports without ComfyUI or torch present (unit-testable on CPU
CI); torch and imageio are only touched inside guarded conversion helpers.

## Node reference

### Raccord Project (`RaccordProject`)
`path (STRING)` → `project (RACCORD_PROJECT)`

Opens an initialized raccord project (run `raccord init` first). Validates
the directory and backend eagerly. Wire the handle into every other
raccord node.

### Raccord Compile Shot (`RaccordCompileShot`)
`project, shot_id (STRING), [backend (STRING), attempt (INT, default 0)]` →
`positive (STRING), negative (STRING), references (IMAGE), lora_specs (STRING), seed (INT), chain_image (IMAGE)`

Compiles the shot's conditioning deterministically (I2) — identical inputs
produce byte-identical outputs, verified in tests. `positive`/`negative`
are compiler artifacts for wiring into your text encoders, never for
editing (I6). `references` is the framing-aware reference selection
decoded as an image batch; `lora_specs` is a JSON list of
`{name, role, content_hash, weight}` pins to apply with your loader;
`seed` feeds your sampler; `chain_image` carries the chain frame for
chained shots (connect to your I2V input). `attempt` moves only the seed;
the pipeline's first render is attempt 1.

### Raccord Contract Preview (`RaccordContract`)
`project, shot_id` → `contract (STRING)`

The shot's continuity contract — every verifiable obligation with rule
provenance and thresholds — BEFORE you spend GPU time.

### Raccord Continuity Lint (`RaccordLint`)
`project, shot_id, frames (IMAGE)` →
`classification (STRING), score (FLOAT), diagnosis (STRING)`

Judges your sampler's frames against the shot's contract through the exact
pipeline code path (checks + verdict fusion). `classification` is
`pass | pass_with_warnings | repairable | fail`; `score` is the worst
per-check scalar (the binding constraint; 0.0 when no structured check
scored). Frames-first verification needs a real-ML check stack (`[ml]`
extra); the built-in fake family is bytes-native and refuses with a clear
message.

### Raccord Persist Take (`RaccordPersistTake`)
`project, shot_id, [video_path (STRING), frames (IMAGE), source (STRING)]` →
`take_id (STRING)`

Round-trips an external render into the pipeline as an immutable,
content-addressed take (I3). Prefer `video_path` (any format, e.g. from a
video-save node); the `frames` route encodes MP4 and needs raccord's
`[ml]` extra. The persisted take verifies, accepts/overrides, reports, and
exports like any pipeline take — `raccord rerender` refuses it honestly
(no conditioning bundle to recompile).

## Example workflow: compile → your sampler → lint → persist

ComfyUI API-format JSON (queueable via `/prompt`; illustrative model/VAE
names — substitute your own checkpoint and video-save nodes):

```json
{
  "1": {
    "class_type": "RaccordProject",
    "inputs": { "path": "C:/films/noir-short" }
  },
  "2": {
    "class_type": "RaccordCompileShot",
    "inputs": { "project": ["1", 0], "shot_id": "01ARZ3NDEKTSV4RRFFQ69G5FAV", "attempt": 1 }
  },
  "3": {
    "class_type": "CheckpointLoaderSimple",
    "inputs": { "ckpt_name": "wan2.1_t2v_14b.safetensors" }
  },
  "4": {
    "class_type": "CLIPTextEncode",
    "inputs": { "clip": ["3", 1], "text": ["2", 0] }
  },
  "5": {
    "class_type": "CLIPTextEncode",
    "inputs": { "clip": ["3", 1], "text": ["2", 1] }
  },
  "6": {
    "class_type": "EmptyLatentVideo",
    "inputs": { "width": 832, "height": 480, "length": 33, "batch_size": 1 }
  },
  "7": {
    "class_type": "KSampler",
    "inputs": {
      "model": ["3", 0],
      "positive": ["4", 0],
      "negative": ["5", 0],
      "latent_image": ["6", 0],
      "seed": ["2", 4],
      "steps": 30,
      "cfg": 6.0,
      "sampler_name": "euler",
      "scheduler": "normal",
      "denoise": 1.0
    }
  },
  "8": {
    "class_type": "VAEDecode",
    "inputs": { "samples": ["7", 0], "vae": ["3", 2] }
  },
  "9": {
    "class_type": "RaccordLint",
    "inputs": { "project": ["1", 0], "shot_id": "01ARZ3NDEKTSV4RRFFQ69G5FAV", "frames": ["8", 0] }
  },
  "10": {
    "class_type": "RaccordPersistTake",
    "inputs": {
      "project": ["1", 0],
      "shot_id": "01ARZ3NDEKTSV4RRFFQ69G5FAV",
      "frames": ["8", 0],
      "source": "comfyui"
    }
  }
}
```

Reading the wiring: node 2 compiles the shot; its positive/negative texts
feed your CLIP encodes, its seed drives your KSampler; the decoded frames
flow both into `RaccordLint` (verdict inside the graph) and
`RaccordPersistTake` (the take lands in the project, ready for
`raccord report`, accept/override, and export). Wire node 2's
`references`/`chain_image` outputs into IPAdapter/I2V nodes as your model
family supports.
