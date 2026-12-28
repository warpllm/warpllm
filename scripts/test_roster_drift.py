"""Tests for roster_drift.py. Only the network is faked; the roster is real YAML.

uv run --with pyyaml --with pytest pytest scripts/test_roster_drift.py
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import roster_drift as rd

TODAY = dt.date(2026, 12, 26)


def roster(**providers) -> dict:
    return {"providers": providers}


def provider(models: dict, base_url="https://api.example.com/v1", env_api_key="EXAMPLE_API_KEY") -> dict:
    return {"base_url": base_url, "env_api_key": env_api_key, "models": models}


def serving(*ids, **extra):
    """A fake provider whose `/models` lists `ids` and refuses a missing key."""

    def fetch(url, headers):
        if not headers and "openrouter" not in url and "opencode" not in url:
            raise rd.SourceError(f"{url}: HTTP Error 401: Unauthorized")
        return {"data": [{"id": i, **extra.get(i, {})} for i in ids]}

    return fetch


def run(registry, fetch, env=None):
    return rd.check(registry, {"EXAMPLE_API_KEY": "k"} if env is None else env, TODAY, fetch)


class TestDeprecationDates:
    @pytest.mark.parametrize(
        ("date", "expected"),
        [
            ("2026-12-26", "retired 2026-12-26"),
            ("2026-12-01", "retired 2026-12-01"),
            ("2026-12-31", "retires 2026-12-31"),
            ("2027-01-25", "retires 2027-01-25"),
        ],
    )
    def test_a_passed_or_near_date_is_a_finding(self, date, expected):
        registry = roster(ex=provider({"ex/m": {"deprecation_date": date}}))
        findings, _, _ = run(registry, serving("m"))
        assert len(findings) == 1 and expected in findings[0]

    def test_a_date_past_the_warning_window_is_quiet(self):
        registry = roster(ex=provider({"ex/m": {"deprecation_date": "2027-01-26"}}))
        assert run(registry, serving("m")) == ([], ["ex: 1 entries checked against 1 listed names"], [])

    def test_dates_are_checked_even_when_the_list_cannot_be(self):
        registry = roster(ex=provider({"ex/m": {"deprecation_date": "2026-12-11"}}))
        findings, coverage, _ = run(registry, serving("m"), env={})
        assert "retired 2026-12-11" in findings[0]
        assert coverage == ["ex: model list not checked, EXAMPLE_API_KEY is not set"]


class TestModelList:
    def test_an_entry_missing_upstream_is_a_finding(self):
        registry = roster(ex=provider({"ex/gone": {}, "ex/here": {}}))
        findings, _, _ = run(registry, serving("here"))
        assert findings == ["- `ex/gone`: `gone` is no longer in the provider's model list."]

    def test_the_wire_name_is_what_is_matched(self):
        registry = roster(ex=provider({"ex/alias": {"model": "alias-20261101"}}))
        assert run(registry, serving("alias-20261101"))[0] == []
        assert len(run(registry, serving("alias"))[0]) == 1

    def test_listed_aliases_count_as_listed(self):
        registry = roster(ex=provider({"ex/large-4-0": {}}))
        fetch = serving("large-4", **{"large-4": {"aliases": ["large-4-0"]}})
        assert run(registry, fetch)[0] == []

    def test_a_router_listed_under_the_providers_namespace_matches_its_bare_name(self):
        registry = roster(openrouter=provider({"openrouter/auto": {}}, base_url="https://openrouter.ai/api/v1"))
        assert run(registry, serving("openrouter/auto"), env={})[0] == []

    @pytest.mark.parametrize(
        ("endpoints", "gone"),
        [
            ({"data": {"endpoints": [{"name": "sol"}]}}, False),
            (rd.NotFound("404"), True),
            ({"data": {"endpoints": []}}, True),
        ],
    )
    def test_an_unlisted_openrouter_slug_is_confirmed_against_its_endpoints(self, endpoints, gone):
        # `openai/gpt-5.6` is a redirect alias: absent from the list, still served.
        registry = roster(
            openrouter=provider(
                {"openrouter/openai/gpt-5.6": {"model": "openai/gpt-5.6"}}, base_url="https://openrouter.ai/api/v1"
            )
        )

        def fetch(url, headers):
            if url == "https://openrouter.ai/api/v1/models/openai/gpt-5.6/endpoints":
                if isinstance(endpoints, Exception):
                    raise endpoints
                return endpoints
            return {"data": [{"id": "openai/gpt-5.6-sol"}]}

        findings, _, broken = run(registry, fetch, env={})
        assert broken == [] and len(findings) == int(gone)

    def test_an_openrouter_endpoints_page_that_errors_is_broken(self):
        registry = roster(
            openrouter=provider({"openrouter/x/y": {"model": "x/y"}}, base_url="https://openrouter.ai/api/v1")
        )

        def fetch(url, headers):
            if url.endswith("/endpoints"):
                raise rd.SourceError("HTTP Error 502: Bad Gateway")
            return {"data": [{"id": "other"}]}

        assert run(registry, fetch, env={})[2] == ["- `openrouter`: HTTP Error 502: Bad Gateway"]

    def test_public_lists_are_read_without_a_key(self):
        registry = roster(opencode=provider({"opencode/m": {}}, base_url="https://opencode.ai/zen/v1"))
        findings, _, broken = run(registry, serving("other"), env={})
        assert len(findings) == 1 and broken == []


class TestBrokenSources:
    """A source that cannot be read must never look like a clean one."""

    @pytest.mark.parametrize(
        "body",
        [{"data": []}, {"error": "nope"}, {"data": [{"name": "no id"}]}, {"data": [{"id": "m"}], "has_more": True}],
    )
    def test_an_empty_or_unexpected_list_is_broken(self, body):
        registry = roster(ex=provider({"ex/m": {}}))
        findings, coverage, broken = run(registry, lambda url, headers: body)
        assert findings == [] and coverage == [] and len(broken) == 1

    def test_an_empty_key_is_unset(self):
        # GitHub passes a secret that does not exist as an empty string.
        registry = roster(ex=provider({"ex/m": {}}))
        _, coverage, broken = run(registry, serving("m"), env={"EXAMPLE_API_KEY": ""})
        assert broken == [] and "not set" in coverage[0]

    def test_a_rejected_key_is_broken_not_unchecked(self):
        def rejects(url, headers):
            raise rd.SourceError(f"{url}: HTTP Error 401: Unauthorized")

        registry = roster(ex=provider({"ex/m": {}}))
        assert run(registry, rejects)[2] == ["- `ex`: https://api.example.com/v1/models: HTTP Error 401: Unauthorized"]

    def test_anthropic_is_sent_its_own_auth_header(self):
        registry = roster(anthropic=provider({"anthropic/m": {}}, base_url="https://api.anthropic.com/v1"))

        def fetch(url, headers):
            if headers.get("x-api-key") != "k" or "anthropic-version" not in headers:
                raise rd.SourceError("401")
            return {"data": [{"id": "m"}]}

        assert run(registry, fetch) == ([], ["anthropic: 1 entries checked against 1 listed names"], [])


class TestMain:
    def test_exit_status_tells_findings_from_broken_sources(self, monkeypatch, tmp_path):
        monkeypatch.setattr(rd, "SPECS", tmp_path / "specs.yaml")
        out = tmp_path / "out.md"

        def main_with(models, fetch):
            (tmp_path / "specs.yaml").write_text(yaml.safe_dump(roster(ex=provider(models))))
            monkeypatch.setattr(rd, "fetch_json", fetch)
            monkeypatch.setenv("EXAMPLE_API_KEY", "k")
            return rd.main(["--out", str(out)])

        assert main_with({"ex/m": {}}, serving("m")) == 0 and out.read_text() == ""
        assert main_with({"ex/gone": {}}, serving("m")) == 1 and "`ex/gone`" in out.read_text()
        assert main_with({"ex/m": {}}, lambda u, h: {"data": []}) == 2 and "could not be read" in out.read_text()


def test_every_shipped_entry_has_a_wire_name_the_check_can_match():
    """Against the real roster: an upstream that lists every wire name is clean.

    Catches an entry whose name the script derives differently from warpllm,
    which would report a healthy model as gone every single day.
    """
    registry = yaml.safe_load(rd.SPECS.read_text())
    names = {rd.upstream_name(k, s) for p in registry["providers"].values() for k, s in p["models"].items()}
    env = {p["env_api_key"]: "k" for p in registry["providers"].values() if p.get("env_api_key")}
    findings, coverage, broken = rd.check(
        registry, env, dt.date(2026, 1, 1), lambda u, h: {"data": [{"id": n} for n in names]}
    )
    assert (findings, broken) == ([], [])
    assert len(coverage) == len(registry["providers"])
