"""Report roster entries that have stopped answering upstream, or soon will.

The roster fails closed for names it does not know, and fails OPEN for names
it does: a registered model resolves and sends a request until someone removes
it, whether or not the provider still serves it. That is how
`openai/gpt-5-nano`, the model in the README quickstart, kept failing every new
user's first request for ten days after OpenAI shut it down on 2026-12-11.
Nobody noticed until a person compared the roster against OpenAI's
deprecations page by hand.

This makes that comparison daily, against two sources:

- The roster's own `deprecation_date`s. Needs no network. A date that has
  passed means the entry is dead. One within WARN_DAYS means it is about to be.
- Each provider's `/models` list. A registered model missing from it is
  already failing. OpenRouter's list leaves out redirect aliases
  (`openai/gpt-5.6` answers as `gpt-5.6-sol`), so a slug missing there is
  confirmed against its own endpoints page before it is reported. OpenRouter and OpenCode publish theirs openly. The
  first-party providers need the provider's API key in the environment, under
  the provider's `env_api_key`. Without the key, that provider is reported as
  unchecked, never as clean.

Run it from anywhere:

    uv run --with pyyaml scripts/roster_drift.py [--out findings.md]

Prints a coverage line per provider on stderr and the findings, as markdown,
to stdout or `--out`. Exit status: 0 nothing found, 1 findings, 2 a source
could not be read. A list that is empty or unreadable is a broken source,
never "nothing gone": a check that cannot see must not report all clear.

Scope, deliberately: this only speaks about entries the roster already has.
Discovering upstream models the roster lacks is the other half of #69. Until
it lands, new releases still need a person to notice them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SPECS = REPO / "crates" / "warpllm" / "src" / "registry" / "specs.yaml"
WARN_DAYS = 30

# Model lists anyone can read. Every other provider's needs its API key.
PUBLIC = {"opencode", "openrouter"}

Fetch = Callable[[str, dict], dict]


class SourceError(Exception):
    """A provider's model list could not be read or held nothing."""


class NotFound(SourceError):
    """The URL answered 404: the thing asked about does not exist."""


def fetch_json(url: str, headers: dict) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "warpllm-roster-drift", **headers})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as err:
        raise (NotFound if err.code == 404 else SourceError)(f"{url}: {err}") from err
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
        raise SourceError(f"{url}: {err}") from err


def upstream_name(model_key: str, spec: dict | None) -> str:
    """What warpllm sends on the wire, as `gen_model_roster.py` derives it."""
    return (spec or {}).get("model") or model_key.rsplit("/", 1)[-1]


def auth_headers(name: str, provider: dict, env: dict) -> dict | None:
    """Headers that read the provider's list. None when its key is unset."""
    if name in PUBLIC:
        return {}
    key = env.get(provider.get("env_api_key", ""))
    if not key:
        return None
    if name == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    return {"Authorization": f"Bearer {key}"}


def listed_ids(name: str, provider: dict, headers: dict, fetch: Fetch) -> set[str]:
    """Every name the provider's `/models` answers to.

    A provider listing its own routers under its own namespace
    (`openrouter/auto`) is also matched without the prefix, since the
    roster sends the bare `auto`. Mistral lists each model's `aliases` too.
    """
    url = provider["base_url"].rstrip("/") + "/models"
    if name == "anthropic":
        url += "?limit=1000"
    body = fetch(url, headers)
    if body.get("has_more"):
        raise SourceError(f"{url}: paginated past one page; raise the limit")
    models = body.get("data")
    if not isinstance(models, list) or not models:
        raise SourceError(f"{url}: no models in the response")
    ids = set()
    for model in models:
        ids.add(model["id"])
        ids.update(model.get("aliases") or [])
    ids.update(i.removeprefix(f"{name}/") for i in list(ids))
    return ids


def date_findings(models: dict, today: dt.date) -> list[str]:
    findings = []
    for key, spec in models.items():
        raw = (spec or {}).get("deprecation_date")
        if not raw:
            continue
        retires = dt.date.fromisoformat(raw)
        if retires <= today:
            findings.append(f"- `{key}`: retired {raw}. Requests to it fail; remove the entry.")
        elif retires <= today + dt.timedelta(days=WARN_DAYS):
            findings.append(f"- `{key}`: retires {raw}. Plan its removal for that release.")
    return findings


def still_routed(name: str, provider: dict, wire: str, fetch: Fetch) -> bool:
    """OpenRouter only: whether an unlisted slug still resolves to endpoints.

    A redirect alias answers with its target's endpoints. A dead slug answers
    404. `~` aliases report zero endpoints by design, but they are listed, so
    they never reach here.
    """
    if name != "openrouter":
        return False
    try:
        body = fetch(f"{provider['base_url'].rstrip('/')}/models/{wire}/endpoints", {})
    except NotFound:
        return False
    return bool(body["data"]["endpoints"])


def listing_findings(name: str, provider: dict, ids: set[str], fetch: Fetch) -> list[str]:
    findings = []
    for key, spec in provider["models"].items():
        wire = upstream_name(key, spec)
        if wire not in ids and not still_routed(name, provider, wire, fetch):
            findings.append(f"- `{key}`: `{wire}` is no longer in the provider's model list.")
    return findings


def check(registry: dict, env: dict, today: dt.date, fetch: Fetch) -> tuple[list[str], list[str], list[str]]:
    """Return (findings, coverage lines, broken sources), in roster order."""
    findings, coverage, broken = [], [], []
    for name, provider in registry["providers"].items():
        models = provider["models"]
        findings += date_findings(models, today)
        headers = auth_headers(name, provider, env)
        if headers is None:
            coverage.append(f"{name}: model list not checked, {provider.get('env_api_key')} is not set")
            continue
        try:
            ids = listed_ids(name, provider, headers, fetch)
            findings += listing_findings(name, provider, ids, fetch)
        except (SourceError, KeyError, TypeError, AttributeError) as err:
            broken.append(f"- `{name}`: {err}")
            continue
        coverage.append(f"{name}: {len(models)} entries checked against {len(ids)} listed names")
    return findings, coverage, broken


def render(findings: list[str], broken: list[str]) -> str:
    parts = []
    if findings:
        parts += ["Roster entries that are failing upstream or about to:", "", *findings, ""]
    if broken:
        parts += ["Sources that could not be read, so their entries went unchecked:", "", *broken, ""]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write the findings here instead of stdout")
    args = parser.parse_args(argv)

    registry = yaml.safe_load(SPECS.read_text())
    today = dt.datetime.now(dt.timezone.utc).date()
    findings, coverage, broken = check(registry, dict(os.environ), today, fetch_json)

    print("\n".join(coverage), file=sys.stderr)
    report = render(findings, broken)
    if args.out:
        args.out.write_text(report)
    else:
        sys.stdout.write(report)
    if broken:
        return 2
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
