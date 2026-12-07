"""Settings, event logging, FastAPI telemetry lock-down and the VLM contracts added in Phase 2."""
import json
import logging

import pytest

from kineedge import app as appmod
from kineedge import config, exercises, vlm


def test_settings_defaults_and_bounds(monkeypatch):
    s = config.Settings.from_env()
    assert (s.max_sessions, s.idle_ttl_s, s.teach_max_ms, s.teach_max_frames) == (4, 120, 60000, 2000)
    monkeypatch.setenv("KINEEDGE_SESSION_IDLE_S", "30")
    monkeypatch.setenv("KINEEDGE_EXPERIMENTAL", "on")
    s = config.Settings.from_env()
    assert s.idle_ttl_s == 30 and s.experimental
    monkeypatch.setenv("KINEEDGE_MAX_SESSIONS", "500")
    with pytest.raises(ValueError, match="KINEEDGE_MAX_SESSIONS"):
        config.Settings.from_env()


def test_events_are_json_lines_without_payloads():
    records = []
    handler = logging.Handler()
    handler.emit = lambda r: records.append(r.getMessage())
    config.log.addHandler(handler)
    old = config.log.level
    config.log.setLevel(logging.INFO)
    try:
        config.event("session_created", session="abc123", mode="teach")
    finally:
        config.log.removeHandler(handler)
        config.log.setLevel(old)
    line = json.loads(records[-1])
    assert line["event"] == "session_created" and line["session"] == "abc123" and "ts" in line


def test_fastapi_telemetry_is_switched_off():
    t = appmod.app._telemetry
    assert t["auto_configure"] is False and not t["tracing"] and not t["metrics"] and not t["logs"]


def test_output_guard():
    assert vlm.guard_text("a person standing, arm visible") == "a person standing, arm visible"
    assert vlm.guard_text("this looks unsafe") == "" and vlm.guard_text("Pain in the shoulder") == ""
    assert len(vlm.guard_text("x" * 500)) == 160 and vlm.guard_text(None) == ""


def _types(node):
    if isinstance(node, dict):
        if "type" in node:
            yield node["type"]
        for v in node.values():
            yield from _types(v)
    elif isinstance(node, list):
        for v in node:
            yield from _types(v)


def test_exercise_proposal_schema_cannot_carry_numbers():
    schema = vlm.exercise_proposal_schema()
    body = schema["json_schema"]["schema"]
    assert set(_types(body)) <= {"object", "string", "array"}  # no number/integer anywhere
    assert body["properties"]["exercise_id"]["enum"] == [*exercises.REGISTRY, "unsupported"]
    assert body["additionalProperties"] is False and schema["json_schema"]["strict"] is True


HACKATHON_PROMPT_START = (
    "You check camera framing for a movement-tracking app. Needed in view: the person's left shoulder, left elbow "
    "and left hip (the person's own left). Look only at this image and pick exactly one category:\n"
    "person_outside_frame: no person, or almost none of the person, is visible\n"
    "limb_cropped: a person is visible but the needed arm, shoulder or hip is cut off by the image edge\n")


def test_framing_prompt_is_unchanged_for_the_arm_and_names_the_squat_joints():
    assert vlm.framing_prompt("left").startswith(HACKATHON_PROMPT_START)
    assert vlm.framing_prompt("left", "single_arm_raise_front") == vlm.framing_prompt("left")
    squat = vlm.framing_prompt("right", "squat_knee_side")
    assert "right hip, right knee and right ankle" in squat and "needed leg, hip, knee or ankle" in squat
    assert "elbow" not in squat


def test_experimental_specs_are_on_by_default_and_can_be_hidden(monkeypatch):
    monkeypatch.delenv("KINEEDGE_EXPERIMENTAL", raising=False)
    assert config.Settings.from_env().experimental  # v1 offers the squat (D-23), labelled experimental
    monkeypatch.setenv("KINEEDGE_EXPERIMENTAL", "off")
    assert not config.Settings.from_env().experimental
