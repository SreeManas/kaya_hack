"""LEDIS Streamlit dashboard application entry point."""

from ui.dashboard import render_dashboard


def main() -> None:
    """Launch the unified LEDIS Streamlit dashboard."""
    render_dashboard()


if __name__ == "__main__":
    main()
