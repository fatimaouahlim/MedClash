"""Application entrypoint for launching MedClash HomeView locally."""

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

from ui.home_view import HomeView


def main(page: ft.Page) -> None:
    """Configure mobile-first window settings and mount ``HomeView``."""
    page.title = "MedClash"
    page.theme_mode = ft.ThemeMode.LIGHT
    page.bgcolor = "#F8FAFC"

    # Simulate a mobile portrait viewport when running on macOS/Windows/Linux desktop.
    if hasattr(page, "window") and page.window is not None:
        page.window.width = 430
        page.window.height = 860
        page.window.min_width = 360
        page.window.min_height = 640

    home_view = HomeView(page)
    page.views.clear()
    page.views.append(home_view)
    page.update()


if __name__ == "__main__":
    if hasattr(ft, "run"):
        ft.run(main)
    else:
        ft.app(target=main)
