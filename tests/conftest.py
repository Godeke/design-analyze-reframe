"""Pytest configuration: skip heavy `@pytest.mark.stability` tests unless `--run-stability` is passed."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-stability",
        action="store_true",
        default=False,
        help="Run optional numerical stability, NIST StRD, Wilkinson, and Hypothesis fuzz tests.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-stability"):
        return
    skip_marker = pytest.mark.skip(reason="Optional stability suite (run with: pytest --run-stability)")
    for item in items:
        if "stability" in item.keywords:
            item.add_marker(skip_marker)
