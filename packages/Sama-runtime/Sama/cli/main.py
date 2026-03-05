"""Sama CLI entry point.

Usage example::

    sama doctor
    sama benchmark
    sama omz list
"""

from __future__ import annotations

import typer

app = typer.Typer(
    name="sama",
    help="Sama SDK — pipeline-first OpenVINO inference for drones.",
    no_args_is_help=True,
)


@app.command()
def doctor() -> None:
    """Check that OpenVINO, devices, MQTT, and sensors are available.

    Usage example::

        sama doctor
    """
    typer.echo("Sama doctor — not yet implemented (Phase 9)")


@app.command()
def benchmark() -> None:
    """Run latency + memory benchmark on current hardware.

    Usage example::

        sama benchmark
    """
    typer.echo("Sama benchmark — not yet implemented (Phase 9)")


if __name__ == "__main__":
    app()
