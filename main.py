"""Flet entry point for MedClash."""

import flet as ft

from ui.mobile_view import build_mobile_app


def main(page: ft.Page) -> None:
    """Start the mobile-first MedClash interface."""
    build_mobile_app(page)


if __name__ == "__main__":
    ft.run(main, view=ft.AppView.FLET_APP)
