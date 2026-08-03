"""HTTP interface for OpenBook."""

from __future__ import annotations

from openbook.web.app import create_app, serve

__all__ = ["create_app", "serve"]
