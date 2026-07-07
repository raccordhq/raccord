"""Architecture tests (acceptance 5): I1 layer imports and I5 heavy-ML isolation.

Static analysis over the source tree — nothing is imported or executed.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "raccord"
NODE_PACK = Path(__file__).resolve().parent.parent / "comfyui_raccord"

# CLAUDE.md layer map: strict downward imports only. "api" is the single
# public facade module (M10): the only unit besides cli that may see the
# adapters/orchestrate/repair machinery together.
ALLOWED_LAYER_IMPORTS = {
    "core": set(),
    "world": {"core"},
    "compile": {"world", "core"},
    "adapters": {"compile", "core"},
    "orchestrate": {"compile", "lint", "world", "core"},
    "lint": {"world", "core"},
    "repair": {"lint", "world", "core"},
    "report": {"lint", "world", "core"},
    "export": {"world", "core"},
    "api": {"adapters", "orchestrate", "repair", "report", "compile", "lint", "world", "core"},
    "ui": {"api", "report", "world", "core"},
    "cli": {"api", "export", "report", "ui", "world", "core"},
}

# Single-module layers: top-level .py files that are layers of their own.
MODULE_LAYERS = {"api"}

# M10 acceptance 1: the cli and ui trees route ALL engine work through
# raccord.api — no direct imports of these layers anywhere in either tree
# (stronger than M9, which allowed orchestrate through ui/facade.py).
FACADE_ONLY_LAYERS = {"compile", "lint", "orchestrate", "adapters", "repair"}

# I5: heavy ML libraries may only be imported by implementation modules
# behind ports, which live under adapters/, lint/, or repair/ (M7). Within
# those layers, ports modules and package inits must stay ML-free — only
# impl modules may import the real thing.
HEAVY_ML_MODULES = {
    "torch",
    "insightface",
    "open_clip",
    "torchvision",
    "onnxruntime",
    "imageio",
    "transformers",
}
HEAVY_ML_ALLOWED_LAYERS = {"adapters", "lint", "repair"}
HEAVY_ML_FORBIDDEN_STEMS = {"ports", "__init__"}


def _module_files() -> list[Path]:
    files = sorted(SRC.rglob("*.py"))
    assert files, f"no sources found under {SRC}"
    return files


def _layer_of(path: Path) -> str | None:
    parts = path.relative_to(SRC).parts
    if len(parts) == 1:  # top-level module: a layer of its own (api) or none (__init__)
        return path.stem if path.stem in MODULE_LAYERS else None
    return parts[0]


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # resolve relative imports against the package
                package_parts = ("raccord", *path.relative_to(SRC).parts[:-1])
                base = package_parts[: len(package_parts) - node.level + 1]
                suffix = (node.module,) if node.module else ()
                modules.add(".".join(base + suffix))
            elif node.module:
                modules.add(node.module)
    return modules


def test_layer_imports_flow_downward() -> None:
    violations = []
    for path in _module_files():
        layer = _layer_of(path)
        if layer is None:
            continue
        allowed = ALLOWED_LAYER_IMPORTS[layer] | {layer}
        for module in _imported_modules(path):
            parts = module.split(".")
            if parts[0] != "raccord" or len(parts) == 1:
                continue
            if parts[1] not in allowed:
                violations.append(f"{path.relative_to(SRC)}: {layer} imports raccord.{parts[1]}")
    assert not violations, "I1 violated:\n" + "\n".join(violations)


def test_no_heavy_ml_imports_outside_impl_modules() -> None:
    violations = []
    for path in _module_files():
        heavy = {m.split(".")[0] for m in _imported_modules(path)} & HEAVY_ML_MODULES
        if not heavy:
            continue
        is_impl_module = (
            _layer_of(path) in HEAVY_ML_ALLOWED_LAYERS and path.stem not in HEAVY_ML_FORBIDDEN_STEMS
        )
        if not is_impl_module:
            violations.append(f"{path.relative_to(SRC)}: imports {sorted(heavy)}")
    assert not violations, "I5 violated:\n" + "\n".join(violations)


def test_layer_map_covers_all_packages() -> None:
    packages = {p.name for p in SRC.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
    modules = {p.stem for p in SRC.glob("*.py") if p.stem != "__init__"}
    assert packages | modules == set(ALLOWED_LAYER_IMPORTS)
    assert modules == MODULE_LAYERS


def test_cli_and_ui_reach_the_engine_only_through_the_facade() -> None:
    """M10 acceptance 1: no direct compile/lint/orchestrate/... imports.

    The grep-test made durable: every module under cli/ and ui/ must route
    engine work through raccord.api. The layer map above already implies
    this; the explicit test keeps the acceptance criterion self-describing
    and survives future loosening of the map.
    """
    violations = []
    for tree in (SRC / "cli", SRC / "ui"):
        for path in sorted(tree.rglob("*.py")):
            touched = {
                module
                for module in _imported_modules(path)
                if module.split(".")[0] == "raccord"
                and len(module.split(".")) > 1
                and module.split(".")[1] in FACADE_ONLY_LAYERS
            }
            if touched:
                violations.append(f"{path.relative_to(SRC)}: {sorted(touched)}")
    assert not violations, "cli/ui must reach the engine only through raccord.api:\n" + "\n".join(
        violations
    )


def test_node_pack_imports_only_the_facade() -> None:
    """M10: comfyui_raccord is a thin wrapper — raccord.api and nothing else.

    Zero logic duplication enforced structurally: if a node needed another
    raccord layer, that need belongs in the facade.
    """
    files = sorted(NODE_PACK.rglob("*.py"))
    assert files, f"no node pack sources under {NODE_PACK}"
    violations = []
    for path in files:
        for module in _imported_modules(path):
            parts = module.split(".")
            if parts[0] != "raccord":
                continue
            if len(parts) > 1 and parts[1] != "api":
                violations.append(f"{path.name}: imports {module}")
    assert not violations, "comfyui_raccord may import only raccord.api:\n" + "\n".join(violations)
