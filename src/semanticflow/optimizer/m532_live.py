from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from semanticflow.optimizer.m522_live_acquisition import (
    AmbiguousDispatchError,
    LiveAcquisitionAdapter,
    ProviderResponseRecord,
)
from semanticflow.optimizer.m522_session import AppendOnlyEventLog
from semanticflow.optimizer.m531_live import (
    _event_state,
    _validate_session_creation,
    _write_artifact_manifest,
    _write_csv,
    _write_json,
    executable_actions,
    finalize_live_artifacts,
)
from semanticflow.optimizer.m532_protocol import (
    build_repeatability_experiment,
    write_csv,
)

ProviderFactory = Callable[[], Any]


def prepare_repeatability_dry_run(output: Path) -> dict[str, Any]:
    config, records, universe, plan = build_repeatability_experiment()
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "frozen_experiment_config.json", config)
    _write_json(output / "authorized_action_universe.json", universe.model_dump(mode="json"))
    write_csv(
        output / "repeatability_sample_manifest.csv",
        [
            {
                "workload_id": row.workload_id,
                "dataset": row.dataset,
                "record_id": row.record_id,
                "text_sha256": row.text_sha256,
                "original_stratum": row.stratum,
                "repeatability_group": row.repeatability_group,
                "selection_score": row.selection_score,
            }
            for row in records
        ],
    )
    _write_csv(output / "request_plan.csv", plan)
    report = {
        "schema_version": "m5.3.2-repeatability-dry-run-v1",
        "paid_provider_initialized": False,
        "provider_requests_made": 0,
        "selected_records": len(records),
        "planned_requests": len(universe.actions),
        "maximum_http_attempts": config["maximum_http_attempts"],
        "maximum_retries_per_request": config["maximum_retries_per_request"],
        "forecast_token_priced_cost_usd": config["forecast_token_priced_cost_usd"],
        "hard_token_priced_cost_usd": config["default_hard_cost_usd"],
        "configuration_fingerprint": config["configuration_fingerprint"],
        "action_universe_fingerprint": universe.universe_fingerprint,
        "authorization_status": "NOT_AUTHORIZED_DRY_RUN",
    }
    _write_json(output / "dry_run_report.json", report)
    _write_artifact_manifest(output, config["configuration_fingerprint"])
    return report


async def execute_repeatability_live(
    output: Path,
    *,
    authorize_paid: bool,
    provider_factory: ProviderFactory | None = None,
    hard_request_limit: int | None = None,
    hard_attempt_limit: int | None = None,
    hard_cost_usd: float | None = None,
) -> dict[str, Any]:
    if not authorize_paid:
        return prepare_repeatability_dry_run(output)
    config, records, universe, plan = build_repeatability_experiment()
    hard_request_limit = hard_request_limit or config["maximum_unique_requests"]
    hard_attempt_limit = hard_attempt_limit or config["maximum_http_attempts"]
    hard_cost_usd = hard_cost_usd or config["default_hard_cost_usd"]
    if hard_request_limit != config["maximum_unique_requests"]:
        raise PermissionError("paid request limit differs from frozen repeatability scope")
    if hard_attempt_limit != config["maximum_http_attempts"]:
        raise PermissionError("attempt limit differs from frozen repeatability scope")
    if hard_cost_usd <= 0 or hard_cost_usd > config["default_hard_cost_usd"]:
        raise PermissionError("cost limit must be positive and no larger than the frozen cap")
    prepare_repeatability_dry_run(output)
    event_log = AppendOnlyEventLog(output / "execution_events.jsonl")
    events = event_log.read()
    _validate_session_creation(events, config, universe)
    if not events:
        event_log.append(
            "session_created",
            {
                "experiment_id": config["experiment_id"],
                "configuration_fingerprint": config["configuration_fingerprint"],
                "action_universe_fingerprint": universe.universe_fingerprint,
                "hard_request_limit": hard_request_limit,
                "hard_attempt_limit": hard_attempt_limit,
                "hard_cost_usd": hard_cost_usd,
                "authorization_method": "explicit_cli_flag_--authorize-paid",
            },
        )
    state = _event_state(event_log.read())
    executable_actions(universe, state)
    unresolved = state["pending"] - set(state["responses"])
    if unresolved:
        event_log.append(
            "status_changed",
            {
                "status": "FAILED_CLOSED",
                "reason": "ambiguous_pending_dispatch",
                "actions": sorted(unresolved),
            },
        )
        raise RuntimeError("ambiguous prior dispatch requires external reconciliation")
    for action_id in sorted(state["pending"] & set(state["responses"])):
        action = universe.action(action_id)
        response = ProviderResponseRecord.model_validate(state["responses"][action_id])
        receipt = LiveAcquisitionAdapter.validate_response(action, response)
        if action_id not in state["receipts"]:
            event_log.append(
                "receipt_persisted",
                {"action_id": action_id, "receipt": receipt.model_dump(mode="json")},
            )
        event_log.append("action_completed", {"action_id": action_id})
    state = _event_state(event_log.read())
    if len(state["completed"]) >= len(universe.actions):
        return finalize_live_artifacts(output, config, records, universe, plan, event_log)
    if provider_factory is None:
        raise RuntimeError("authorized live execution requires a provider factory")
    provider = provider_factory()
    adapter = LiveAcquisitionAdapter(provider)
    text_by_id = {record.record_id: record.text for record in records}
    plan_by_id = {row["action_id"]: row for row in plan}
    event_log.append("status_changed", {"status": "EXECUTING"})
    try:
        for action in executable_actions(universe, _event_state(event_log.read())):
            state = _event_state(event_log.read())
            if action.action_id in state["completed"]:
                continue
            if len(state["completed"]) + 1 > hard_request_limit:
                raise RuntimeError("hard physical-request limit reached")
            if state["attempts"] + action.maximum_attempts > hard_attempt_limit:
                raise RuntimeError("hard HTTP-attempt reservation limit reached")
            reservation = float(plan_by_id[action.action_id]["maximum_reserved_cost_usd"])
            if state["cost_usd"] + reservation > hard_cost_usd:
                raise RuntimeError("hard token-priced cost reservation limit reached")
            event_log.append(
                "action_started",
                {
                    "action_id": action.action_id,
                    "completed_requests_before": len(state["completed"]),
                    "attempts_before": state["attempts"],
                    "cost_before_usd": state["cost_usd"],
                    "reserved_cost_usd": reservation,
                },
            )
            try:
                response = await adapter.dispatch(action, text_by_id[action.record_id])
            except AmbiguousDispatchError as exc:
                event_log.append(
                    "ambiguous_attempt",
                    {
                        "action_id": action.action_id,
                        "attempts": exc.attempts,
                        "error": type(exc).__name__,
                    },
                )
                raise
            event_log.append(
                "provider_response_persisted",
                {"action_id": action.action_id, "response": response.model_dump(mode="json")},
            )
            receipt = adapter.validate_response(action, response)
            event_log.append(
                "receipt_persisted",
                {"action_id": action.action_id, "receipt": receipt.model_dump(mode="json")},
            )
            event_log.append("action_completed", {"action_id": action.action_id})
            if _event_state(event_log.read())["cost_usd"] > hard_cost_usd:
                raise RuntimeError("actual token-priced cost exceeded frozen hard limit")
        event_log.append("status_changed", {"status": "COMPLETE"})
    except Exception as exc:
        event_log.append(
            "status_changed",
            {"status": "FAILED_CLOSED", "reason": type(exc).__name__, "message": str(exc)},
        )
        raise
    finally:
        close = getattr(provider, "aclose", None)
        if close is not None:
            await close()
    return finalize_live_artifacts(output, config, records, universe, plan, event_log)


def run_repeatability(**kwargs: Any) -> dict[str, Any]:
    return asyncio.run(execute_repeatability_live(**kwargs))


def verify_repeatability_scope(output: Path) -> None:
    config, _, universe, _ = build_repeatability_experiment()
    persisted = json.loads((output / "frozen_experiment_config.json").read_text("utf-8"))
    persisted_universe = json.loads((output / "authorized_action_universe.json").read_text("utf-8"))
    if persisted["configuration_fingerprint"] != config["configuration_fingerprint"]:
        raise ValueError("persisted configuration differs from frozen M5.3.2 scope")
    if persisted_universe["universe_fingerprint"] != universe.universe_fingerprint:
        raise ValueError("persisted action universe differs from frozen M5.3.2 scope")
