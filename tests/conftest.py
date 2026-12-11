from __future__ import annotations

import os

import pytest

from tests.controlled_evidence import ControlledEvidenceError, expand, require

_CONTROLLED_ENV = "SEMANTICFLOW_CONTROLLED_EVIDENCE"
_STATE: dict[str, object] = {"controlled_items": 0, "inputs": set()}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--controlled-evidence",
        action="store_true",
        default=os.environ.get(_CONTROLLED_ENV) == "1",
        help=(
            "run tests marked controlled_evidence after verifying their historical, raw-dataset, "
            "and restricted inputs against tests/controlled_evidence_inputs.json; missing or "
            f"altered inputs are errors. Also enabled by {_CONTROLLED_ENV}=1."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "controlled_evidence(*inputs): reproduces research results from controlled evidence "
        "(unpublished historical sessions, raw third-party downloads, or restricted inputs) "
        "listed in tests/controlled_evidence_inputs.json; run only with --controlled-evidence",
    )


def _inputs(item: pytest.Item) -> tuple[str, ...]:
    identifiers = [
        str(argument)
        for marker in item.iter_markers("controlled_evidence")
        for argument in marker.args
    ]
    if not identifiers:
        raise pytest.UsageError(f"{item.nodeid}: controlled_evidence needs input identifiers")
    try:
        return expand(identifiers)
    except ControlledEvidenceError as error:
        raise pytest.UsageError(f"{item.nodeid}: {error}") from error


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    controlled = config.getoption("--controlled-evidence")
    for item in items:
        if item.get_closest_marker("controlled_evidence") is None:
            continue
        inputs = _inputs(item)
        _STATE["controlled_items"] = int(_STATE["controlled_items"]) + 1
        _STATE["inputs"].update(inputs)  # type: ignore[union-attr]
        if not controlled:
            item.add_marker(
                pytest.mark.skip(
                    reason="controlled evidence not exercised in the public suite "
                    f"({', '.join(inputs)}); run with --controlled-evidence"
                )
            )


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("controlled_evidence") is None:
        return
    if not item.config.getoption("--controlled-evidence"):
        return
    try:
        require(_inputs(item))
    except ControlledEvidenceError as error:
        pytest.fail(str(error), pytrace=False)


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    count = int(_STATE["controlled_items"])
    if not count:
        return
    inputs = ", ".join(sorted(_STATE["inputs"]))  # type: ignore[arg-type]
    if config.getoption("--controlled-evidence"):
        terminalreporter.write_line(
            f"controlled evidence: {count} collected test(s) required verified inputs: {inputs}"
        )
    else:
        terminalreporter.write_line(
            f"controlled evidence: {count} collected test(s) were NOT exercised (skipped or "
            f"deselected). This run does not reproduce analyses that depend on: {inputs}. "
            "See docs/REPRODUCIBILITY.md."
        )
