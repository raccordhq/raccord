"""Architecture tests (acceptance 5): I1 layer imports and I5 heavy-ML isolation.

Static analysis over the source tree — nothing is imported or executed.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "raccord"

# CLAUDE.md layer map: strict downward imports only.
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
    "ui": {"report", "orchestrate", "compile", "lint", "world", "core"},
    "cli": {
        "core",
        "world",
        "compile",
        "adapters",
        "orchestrate",
        "lint",
        "repair",
        "report",
        "export",
        "ui",
    },
}

# M9 acceptance 6: within the ui layer, orchestrate is reachable ONLY
# through the narrow facade — every other ui module stays read-only.
UI_ORCHESTRATE_FACADE = "facade"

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
    return parts[0] if len(parts) > 1 else None  # top-level raccord/__init__.py has no layer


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
    assert packages == set(ALLOWED_LAYER_IMPORTS)


def test_ui_imports_orchestrate_only_through_the_facade() -> None:
    violations = []
    for path in sorted((SRC / "ui").rglob("*.py")):
        if path.stem == UI_ORCHESTRATE_FACADE:
            continue
        touches_orchestrate = {
            module
            for module in _imported_modules(path)
            if module.split(".")[:2] == ["raccord", "orchestrate"]
        }
        if touches_orchestrate:
            violations.append(f"{path.relative_to(SRC)}: {sorted(touches_orchestrate)}")
    assert not violations, "ui must reach orchestrate only through ui/facade.py:\n" + "\n".join(
        violations
    )
