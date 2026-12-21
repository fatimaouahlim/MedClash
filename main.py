"""Flet entry point for MedClash."""

from __future__ import annotations

import os
import ssl

if not os.environ.get("SSL_CERT_FILE") and ssl.get_default_verify_paths().cafile is None:
    try:
        import certifi

        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass

import flet as ft

from ui.mobile_view import build_mobile_app


def main(page: ft.Page) -> None:
    """Start the mobile-first MedClash interface."""
    build_mobile_app(page)


if __name__ == "__main__":
    if hasattr(ft, "run"):
        ft.run(main, view=ft.AppView.FLET_APP)
    else:
        ft.app(target=main)
