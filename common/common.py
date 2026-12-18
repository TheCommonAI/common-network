#!/usr/bin/env python3
"""COMMON. — the commons, belonging to everyone and no one.

The Common Network (v0.5.2 Beta).

Copyright (C) 2026 Common AI Inc. Licensed under AGPL-3.0; see LICENSE at
https://github.com/TheCommonAI/common-network. This program comes with
ABSOLUTELY NO WARRANTY.

Usage:
    common                         interactive session (type a question, or a /command)
    common join                    serve a slice of Nanbeige4.3-33B (default)
    common join --foreground       optional terminal session; Ctrl+C stops it
    common join --check            can this machine join? checks only, installs nothing
    common join --model bonsai-8b  serve a different layer-network model
    common join --7                join the seven-node Qwen3.5-122B-A10B preset (--1 through --7)
    common ask "<prompt>"          ask the network (needs `common join` running here)
    common                         then type /benchmark to send ten measured prompts in sequence
    common peers                   who else is on the network right now
    common status                  this node: health, layers, requests served
    common waitlist join           register this installation for the Adelaide launch
    common waitlist                show progress towards 40 installations
    common waitlist --watch        wait for the Adelaide launch to open
    common leave                   take this machine off the network
    common privacy                 what the network keeps, and what it doesn't
    common report [note]           an answer was bad: send the evidence (only after you approve it)
    common update                  check for and install CLI updates
    common help                    this text

`common join` runs in the background by default; use `--foreground` for a terminal session. `common ask` talks to that node's
local API at http://127.0.0.1:11440/v1, so a machine needs join running before
it can ask. Greedy asks (`temperature` 0, the default) use Common Flash
speculative decoding on supported models. The optional Qwen3.5 network uses a
matching-family drafter when every peer supports recurrent-state rollback.

This CLI checks GitHub for newer launcher files on every run and updates
them together (pass --no-update to skip). It never overwrites a copy that lives in
a git checkout -- a clone updates with `git pull`. Pass --force-update (or
COMMON_FORCE_UPDATE=1) to override. An installed copy keeps a .bak of the
version it replaced.

Retired commands from the old whole-model gateway (`demand`, `recommend`,
`contrib`, `serve`, `test`, `--legacy`, `--compose`) still parse so old scripts
get a clear message rather than a crash. They are not how the network works.
"""
import argparse
import hashlib
import http.client
import importlib.util
import io
import json
import os
import platform
import random
import re
import secrets
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import concurrent.futures
import threading
try:
    import requests
    _REQUESTS_SESSION = requests.Session()
except Exception:
    requests = None
    _REQUESTS_SESSION = None

# Not available on Windows. Only used to cap CPU/memory when executing
# model-generated code during thesis scoring; absence degrades to a plain
# wall-clock timeout rather than disabling the check.
try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    _resource = None

# --- Identity ---------------------------------------------------------------
# join.py owns writing/clearing this file (it runs the actual registration).
# This CLI only reads it.
IDENTITY_PATH = Path.home() / ".common-network" / "identity.json"

VERSION = "0.5.2"
RELEASE = "The Common Network"
DEFAULT_GATEWAY = "https://gateway-production-b820.up.railway.app"
REPO = "TheCommonAI/common-network"
UPDATE_URL = f"https://raw.githubusercontent.com/{REPO}/main/common/common.py"
JOIN_SCRIPT_URL = f"https://raw.githubusercontent.com/{REPO}/main/join/join.py"
INSTALL_DIR = Path.home() / ".common-network"

# The model backend a machine serves from. join.py binds llama-server to this
# port on 127.0.0.1 (`--host 127.0.0.1`), and worker.py sits in front of it on
# WORKER_PORT (11435) and forwards here.
#
# 127.0.0.1 and not `localhost`, which is what this path used to say back when
# it spoke to Ollama. On Windows `localhost` resolves to ::1 first, and the
# backend binds IPv4 only -- so the name reaches a socket nobody is listening
# on. join.py and worker.py both spell the address out for that reason, and this
# is the third place it has to be got right.
#
# Written out again rather than imported from join/, deliberately: an installed
# copy has common.py, join.py and runtime.py flat in one directory, so an import
# would resolve on a user's machine -- but this repo keeps them in sibling
# folders, so the same import would fail in this file's own tests. Restating one
# integer is the smaller cost, and all three files that name it live here.
LLAMA_PORT = 11436
LLAMA_URL = f"http://127.0.0.1:{LLAMA_PORT}"

# Which program is speaking, reported to the gateway as X-Common-Client.
#
# The desktop app and this CLI share the gateway, the endpoints and the same
# ~/.common-network/identity.json on purpose -- one machine is one node however
# it joined -- so the program that spoke for a machine is otherwise invisible in
# the gateway's records. The gateway stores this string on registration
# (`nodes.client`, migration 008) so it can answer "how much of the network is
# the app, and how much is the terminal".
#
# The same two spellings common-desktop uses: the header on every gateway
# request, and the `client` field on POST /nodes (join.py sends that one, since
# it is the file that registers). Self-reported and trivially forgeable, so it
# is a usage statistic and never an authorisation input.
CLIENT = f"common-cli/{VERSION}"

# How long to wait for an answer. Must stay ABOVE the gateway's own read
# timeout (forward_read_timeout_seconds, 180s), because the gateway's failure
# carries which node died and why, while a socket timeout here can only say
# "timed out". The inner timeout has to be the one that fires. Cold starts are
# the reason the number is large at all: a 7B model on a donated laptop takes
# ~57s to load before it emits its first token.
#
# `common test` and gateway/tests/test_timeouts.py both read this name.
REQUEST_TIMEOUT_SECONDS = 240


def _exec(argv: list[str]) -> None:
    """Replace this process with argv. Windows has no exec: os.execv there starts a new process and exits
    at once, which hands the console back to the shell while the program is still running (the prompt
    returns, output arrives later, Ctrl+C does nothing). So wait for the child and pass its exit code on."""
    if os.name != "nt":
        os.execv(argv[0], argv)
        return
    child = subprocess.Popen(argv)
    while True:
        try:
            sys.exit(child.wait())
        except KeyboardInterrupt:
            continue  # the child got Ctrl+C too; wait for it to leave cleanly


def gateway_headers(extra: dict | None = None) -> dict:
    """Headers every gateway request carries -- the mirror of common-desktop's
    gatewayHeaders(), so an app user and a terminal user are told apart by one
    string in one place.

    Deliberately not applied to local requests (the model backend, or a node's
    own worker): those leave this machine and have no business carrying it.
    """
    return {"X-Common-Client": CLIENT, **(extra or {})}


# How long a node that has stopped answering stays on the peer list.
#
# Under this it reads as *down*: a laptop that shut its lid, a machine
# mid-restart, a lab that closes overnight. Worth showing, because it is
# coming back. Over it, the honest reading is that whoever lent the machine
# has moved on -- an afternoon in a school lab, a friend who tried it once --
# and listing them forever makes the network look larger than it is, which is
# the one thing a contribution ledger must never do.
#
# Hidden, not deleted: `common peers --all` still shows every row the gateway
# holds, and the row itself is the gateway's to keep or prune.
PEER_GRACE_SECONDS = 24 * 60 * 60

WORDMARK = r""" ██████  ██████  ███    ███ ███    ███  ██████  ███    ██
██      ██    ██ ████  ████ ████  ████ ██    ██ ████   ██
██      ██    ██ ██ ████ ██ ██ ████ ██ ██    ██ ██ ██  ██
██      ██    ██ ██  ██  ██ ██  ██  ██ ██    ██ ██  ██ ██
 ██████  ██████  ██      ██ ██      ██  ██████  ██   ████ ·"""

LOCKUP = "common."  # for tight spaces -- period rendered in blue by print_lockup()


# --- Palette / style ---------------------------------------------------------
# Exactly the four brand colours from the COMMON. design doc. No green, no
# purple, no gradients -- restraint is the point.
PALETTE = {
    "charcoal": (0x28, 0x26, 0x24),
    "paper":    (0xED, 0xE9, 0xE1),
    "dim":      (0x8A, 0x86, 0x81),
    "blue":     (0x92, 0xB4, 0xC8),
    "red":      (0xC8, 0x44, 0x2A),
}


def _enable_windows_ansi() -> None:
    if platform.system() != "Windows":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        pass


def _force_utf8_output() -> None:
    """Pin stdout/stderr to UTF-8 whatever the Windows code page says.

    A Windows console renders the glyph vocabulary (← → ─ │ └) and the banner
    fine -- Python reaches it through the UTF-16 console API. A *redirected*
    stream does not: a pipe or a file gets the locale encoding, which is cp1252
    on most installs, and cp1252 cannot encode any of those characters. The
    result is UnicodeEncodeError and a dead process.

    This file is where that hurt most, because two of the things it runs on
    Windows read a subprocess's redirected output:

      - `common leave` runs join.py with capture_output=True and greps the
        result for "Removed". The child was killed by the UnicodeEncodeError
        printing the ✓, so the message was never written and the check could
        never pass.
      - `common join --permanent` installs a scheduled task that sends both
        streams to join.log, so the node died printing its own banner -- before
        it ever reached the model install.

    errors="replace" is deliberate rather than strict: a glyph is decoration,
    and decoration must never be able to stop the CLI from running. A stream
    that cannot be reconfigured at all (already replaced, closed, or not a
    TextIOWrapper) is left alone -- the banner is worth less than the command.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def _color_enabled() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR") and not _ARGS_NO_COLOR[0]


_ARGS_NO_COLOR = [False]  # set from --no-color in main(); NO_COLOR env already covered above


def fg(text: str, color: str, bold: bool = False) -> str:
    if not _color_enabled():
        return text
    r, g, b = PALETTE[color]
    prefix = ("\033[1m" if bold else "") + f"\033[38;2;{r};{g};{b}m"
    return f"{prefix}{text}\033[0m"


def dim(text: str) -> str:
    return fg(text, "dim")


def blue(text: str, bold: bool = False) -> str:
    return fg(text, "blue", bold)


def red(text: str, bold: bool = False) -> str:
    return fg(text, "red", bold)


def paper(text: str, bold: bool = False) -> str:
    return fg(text, "paper", bold)


# Fixed glyph vocabulary -- see design doc 1.5. Consistency over cleverness.
GLYPH_WORK = dim("·")
GLYPH_ROUTE = blue("→")
GLYPH_RECV = dim("←")
GLYPH_DONE = blue("✓")
GLYPH_FORMING = red("⚠")
GLYPH_FAILED = red("✗")


def comment(text: str) -> str:
    return dim(f"  # {text}")


def print_wordmark() -> None:
    print(paper(WORDMARK, bold=True))


def print_banner_box(subtitle: str) -> None:
    lines = WORDMARK.splitlines()
    width = max(len(l) for l in lines) + 4
    top = dim("╭" + "─" * width + "╮")
    bottom = dim("╰" + "─" * width + "╯")
    print(top)
    print(dim("│") + " " * width + dim("│"))
    for line in lines:
        pad = width - len(line) - 2
        print(dim("│") + "  " + paper(line, bold=True) + " " * pad + dim("│"))
    print(dim("│") + " " * width + dim("│"))
    sub_pad = width - len(subtitle) - 2
    print(dim("│") + "  " + dim(subtitle) + " " * max(sub_pad, 0) + dim("│"))
    print(dim("│") + " " * width + dim("│"))
    print(bottom)


# --- HTTP --------------------------------------------------------------------

def http_json(method: str, url: str, body: dict | None = None, headers: dict | None = None, timeout: float = 20.0, *, client: bool = True):
    data = json.dumps(body).encode() if body is not None else None
    # Every caller of this is either a gateway request or a local model one,
    # so the client string goes on by default and the local calls opt out with
    # client=False. Stamping it here rather than at each of the dozen call
    # sites is what makes "every gateway request carries it" true by
    # construction instead of by remembering.
    headers = gateway_headers(headers) if client else dict(headers or {})

    # Use requests.Session for connection pooling when available; fall back to
    # urllib for streaming or when requests is absent. Map exceptions to the
    # urllib.error types callers already expect.
    if _REQUESTS_SESSION is not None:
        try:
            resp = _REQUESTS_SESSION.request(method, url, json=body, headers=headers, timeout=timeout)
            if resp.status_code >= 400:
                # Build an urllib.error.HTTPError to keep callers unchanged.
                from io import BytesIO
                fp = BytesIO(resp.content or b"")
                raise urllib.error.HTTPError(url, resp.status_code, resp.reason, resp.headers, fp)
            try:
                return resp.json()
            except json.JSONDecodeError:
                # Mirror the urllib behaviour: let the caller see the decode error.
                raise
        except requests.exceptions.RequestException as e:
            raise urllib.error.URLError(str(e))

    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


# --- Adelaide install waitlist ----------------------------------------------

WAITLIST_URL = "https://commonai.com.au/waitlist-api"
WAITLIST_TARGET = 40


class WaitlistError(Exception):
    pass


def _waitlist_state() -> dict:
    try:
        state = json.loads((INSTALL_DIR / "waitlist.json").read_text(encoding="utf-8"))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_waitlist_state(**updates) -> None:
    state = {**_waitlist_state(), **updates}
    INSTALL_DIR.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".waitlist-", dir=INSTALL_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle)
        os.replace(name, INSTALL_DIR / "waitlist.json")
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass


def _waitlist_enrolled() -> bool:
    # The same ID is used by the website wrapper, so its existing installations
    # gain the native launch check when their CLI updates.
    return (INSTALL_DIR / "waitlist-installation-id").exists()


def _waitlist_request(method: str, suffix: str = "", body: dict | None = None) -> dict:
    try:
        answer = http_json(method, WAITLIST_URL + suffix, body, timeout=15, client=False)
    except urllib.error.HTTPError as error:
        if error.code == 403:
            raise WaitlistError("Couldn’t confirm your launch area. Check your local connection and try again.") from None
        raise WaitlistError("The waitlist is temporarily unavailable. Try `common waitlist join` again shortly.") from None
    except (OSError, ValueError, urllib.error.URLError):
        raise WaitlistError("Couldn’t reach the waitlist. Your installation is kept; try again when you’re online.") from None
    if not isinstance(answer, dict):
        raise WaitlistError("The waitlist returned an invalid response. Please try again shortly.")
    return answer


def _waitlist_status() -> dict:
    region = _waitlist_state().get("region", "adelaide" if _waitlist_enrolled() else None)
    suffix = "?area=" + urllib.parse.quote(region, safe="") if isinstance(region, str) and re.fullmatch(r"adelaide|country-[a-z]{2}|us-[a-z]{2}", region) else ""
    identity = INSTALL_DIR / "waitlist-installation-id"
    if identity.exists():
        installation_id = identity.read_text(encoding="utf-8-sig").strip()
        if re.fullmatch(r"[a-f0-9]{32}", installation_id):
            suffix += ("&" if suffix else "?") + "installationId=" + installation_id
    status = _waitlist_request("GET", suffix)
    count = status.get("installations")
    if (type(count) is not int or count < 0 or status.get("target") != WAITLIST_TARGET
            or type(status.get("open")) is not bool or status["open"] != (count >= WAITLIST_TARGET)):
        raise WaitlistError("The waitlist returned an invalid count. Please try again shortly.")
    if status["open"] and _waitlist_enrolled():
        _save_waitlist_state(launch_open=True)
    return status


def _register_waitlist(ticket: str | None = None) -> dict:
    INSTALL_DIR.mkdir(parents=True, exist_ok=True)
    identity = INSTALL_DIR / "waitlist-installation-id"
    try:
        fd = os.open(identity, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(secrets.token_hex(16))
    installation_id = identity.read_text(encoding="utf-8-sig").strip()
    if not re.fullmatch(r"[a-f0-9]{32}", installation_id):
        raise WaitlistError("The saved installation ID is invalid. It has been kept unchanged.")
    if ticket is None:
        ticket = _waitlist_request("GET", "/ticket").get("ticket")
    if not isinstance(ticket, str) or not re.fullmatch(r"[a-f0-9]{64}", ticket):
        raise WaitlistError("Couldn’t obtain an install ticket. Try `common waitlist join` again.")
    result = _waitlist_request("POST", body={"installationId": installation_id, "ticket": ticket})
    if result.get("ok") is not True:
        raise WaitlistError("Your installation could not be counted. Try `common waitlist join` again.")
    # Use the validated status endpoint rather than trusting an arbitrary POST
    # response to unlock the network. Never save the one-use ticket.
    _save_waitlist_state(registered=True, region=result.get("region", "adelaide"), area=result.get("area", "Adelaide"))
    return _waitlist_status()


def _print_waitlist_welcome(status: dict, as_json: bool = False) -> None:
    remaining = max(0, WAITLIST_TARGET - status["installations"])
    area = status.get("area", "Adelaide")
    message = (
        f"You've joined the waitlist for {area}! Once we reach 40 people, the network will be open for usage. "
        f"We only need {remaining} more users until we can open the network in {area}. "
        "Please make sure to install common on any other devices, and get your friends, family and co-workers "
        "to contribute to AI for the people. Let's reopen the commons, together."
    )
    if as_json:
        print(json.dumps({"waitlist": status.get("region", "adelaide"), "area": area, "registered": True, "joined": True, "installations": status["installations"],
                          "target": WAITLIST_TARGET, "remaining": remaining, "open": status["open"],
                          "message": message}))
    else:
        print(message)


def _waitlist_join_ready(as_json: bool = False, *, defer_launch: bool = False) -> bool:
    """Normal join enrols eligible Adelaide installations without a second command."""
    if not _waitlist_enrolled():
        try:
            status = _waitlist_status()
        except WaitlistError as error:
            # An unknown location must not accidentally bypass the Adelaide launch.
            if as_json:
                print(json.dumps({"waitlist": "adelaide", "error": str(error)}))
            else:
                print(str(error), file=sys.stderr)
            return False
        if status.get("eligible") is not True:
            message = "Couldn’t determine your launch area. Connect locally and run common join again."
            print(json.dumps({"error": message}) if as_json else message)
            return False
        try:
            status = _register_waitlist()
            _print_waitlist_welcome(status, as_json)
            return defer_launch or status["open"]
        except (WaitlistError, OSError) as error:
            if as_json:
                print(json.dumps({"waitlist": "adelaide", "error": str(error)}))
            else:
                print(str(error), file=sys.stderr)
            return False
    # Install the persistent service now; its worker waits before loading models.
    return True if defer_launch else _waitlist_ready(as_json)


def _print_waitlist(status: dict, as_json: bool = False) -> None:
    result = {"waitlist": status.get("region", "adelaide"), "area": status.get("area", "Adelaide"), "registered": status.get("registered", _waitlist_state().get("registered", False)),
              "installations": status["installations"], "target": WAITLIST_TARGET, "open": status["open"]}
    if as_json:
        print(json.dumps(result))
        return
    print(paper(f"{result['area']} Waitlist", bold=True))
    print(f"  {result['installations']} / {WAITLIST_TARGET} installations")
    print(dim("  The network is open. Run `common join`." if result["open"]
              else "  Installed and waiting. The network opens at 40."))
    if not _waitlist_enrolled():
        print(dim("  Run `common waitlist join` to count this installation."))


def _waitlist_ready(as_json: bool = False) -> bool:
    if not _waitlist_enrolled() or _waitlist_state().get("launch_open") is True:
        return True
    try:
        status = _waitlist_status()
        if status["open"]:
            return True
        _print_waitlist(status, as_json)
        if not as_json:
            print(dim("  Check again with `common waitlist --watch`."))
    except (WaitlistError, OSError) as error:
        if as_json:
            print(json.dumps({"waitlist": "adelaide", "open": False, "error": str(error)}))
        else:
            print(str(error), file=sys.stderr)
    return False


def cmd_waitlist(rest: list[str], as_json: bool = False) -> None:
    parser = argparse.ArgumentParser(prog="common waitlist")
    parser.add_argument("action", nargs="?", choices=["join"], help="count this installed CLI once")
    parser.add_argument("--watch", action="store_true", help="refresh every 15 seconds until launch")
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args(rest)
    try:
        if options.action == "join":
            status = _register_waitlist(os.environ.pop("COMMON_WAITLIST_TICKET", None))
            _print_waitlist_welcome(status, as_json or options.json)
        else:
            status = _waitlist_status()
            _print_waitlist(status, as_json or options.json)
        while options.watch and not status["open"]:
            time.sleep(15)
            status = _waitlist_status()
            _print_waitlist(status, as_json or options.json)
    except KeyboardInterrupt:
        return
    except (WaitlistError, OSError) as error:
        if as_json or options.json:
            print(json.dumps({"waitlist": "adelaide", "error": str(error)}))
        else:
            print(str(error), file=sys.stderr)
        raise SystemExit(2)


# --- Self-update (same pattern as join.py/chat.py) ---------------------------

def _in_git_work_tree(path: str) -> bool:
    """Is this file inside a git working tree?

    Two copies of this file exist in the world and they need opposite treatment.
    An *installed* copy lives under ~/.common-network and nobody edits it: the
    update channel exists precisely to keep it current. A *checkout* is somebody's
    work in progress, and overwriting it destroys whatever they were doing.

    Asking git is what tells them apart, and it is the right question for both.
    Note that "has uncommitted changes" is NOT the right question: a contributor
    who commits an edit to a branch and then runs the CLI loses that edit from
    the working tree just the same, and `git status` would call the tree clean.

    False whenever git is absent or the answer is unclear -- so an installed
    copy, and any machine without git, keeps self-updating exactly as before.
    """
    try:
        proc = subprocess.run(
            ["git", "-C", os.path.dirname(path), "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and proc.stdout.strip() == "true"


# One archive supplies a consistent launcher, even when only join.py or layers.py changed.
UPDATE_BUNDLE_URL = f"https://codeload.github.com/{REPO}/tar.gz/refs/heads/main"
LAUNCHER_FILES = {
    "common.py": "common/common.py",
    "join.py": "join/join.py",
    "worker.py": "join/worker.py",
    "runtime.py": "join/runtime.py",
    "layers.py": "join/layers.py",
    "chat.py": "chat/chat.py",
}
_LAUNCHER_CURRENT = False


def _fetch_update_bundle() -> dict[str, bytes]:
    # Branch URLs can remain cached after a merge. A unique query bypasses that cache.
    separator = "&" if "?" in UPDATE_BUNDLE_URL else "?"
    request = urllib.request.Request(
        f"{UPDATE_BUNDLE_URL}{separator}common_update={time.time_ns()}",
        headers={"Cache-Control": "no-cache", "User-Agent": "common-update"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            archive = response.read()
    except http.client.HTTPException as error:
        raise ValueError(f"interrupted launcher download: {error}") from error
    wanted = {source: name for name, source in LAUNCHER_FILES.items()}
    bundle = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            for member in tar.getmembers():
                # Only read the six named regular files; never extract archive paths.
                source = member.name.partition("/")[2]
                if source not in wanted or not member.isfile():
                    continue
                data = tar.extractfile(member).read()
                if not data.strip():
                    raise ValueError(f"empty update file: {source}")
                compile(data, source, "exec")
                bundle[wanted[source]] = data
    except (tarfile.TarError, SyntaxError) as error:
        raise ValueError(f"invalid launcher update: {error}") from error
    missing = set(LAUNCHER_FILES) - bundle.keys()
    if missing:
        raise ValueError("incomplete launcher update: missing " + ", ".join(sorted(missing)))
    return bundle


def _install_update_bundle(bundle: dict[str, bytes]) -> list[str]:
    """Serialize bundle installs across the CLI and the background service."""
    directory = Path(__file__).resolve().parent
    with (directory / ".launcher-update.lock").open("ab") as lock:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        return _replace_update_bundle(bundle)


def _replace_update_bundle(bundle: dict[str, bytes]) -> list[str]:
    """Stage every changed file first, then replace; restore originals on a failed swap."""
    current = Path(__file__).resolve()
    checkout = current.parent.parent
    if (checkout / ".git").exists() and current.parent.name == "common":
        targets = {name: checkout / LAUNCHER_FILES[name] for name in bundle}
    else:
        targets = {name: current if name == "common.py" else current.parent / name for name in bundle}
    changes = [name for name, path in targets.items() if not path.exists() or path.read_bytes() != bundle[name]]
    if not changes:
        return []
    with tempfile.TemporaryDirectory(prefix=".launcher-update-", dir=current.parent) as tmp:
        stage = Path(tmp)
        for name in changes:
            new = stage / name
            new.write_bytes(bundle[name])
            if targets[name].exists():
                os.chmod(new, targets[name].stat().st_mode & 0o777)
        replaced = []
        try:
            for name in changes:
                path = targets[name]
                original = stage / (name + ".old")
                if path.exists():
                    os.replace(path, original)
                replaced.append(name)
                os.replace(stage / name, path)
        except OSError:
            for name in reversed(replaced):
                path = targets[name]
                original = stage / (name + ".old")
                if original.exists():
                    os.replace(original, path)
                elif path.exists():
                    path.unlink()
            raise
        for name in changes:
            original = stage / (name + ".old")
            if original.exists():
                try:
                    os.replace(original, str(targets[name]) + ".bak")
                except OSError:
                    pass
            try:
                Path(importlib.util.cache_from_source(str(targets[name]))).unlink(missing_ok=True)
            except (OSError, NotImplementedError):
                pass
    return changes


def _bundle_label(bundle: dict[str, bytes]) -> str:
    version = re.search(rb'^VERSION = "([^"\n]+)"', bundle["common.py"], re.MULTILINE)
    version = version[1].decode() if version else VERSION
    digest = hashlib.sha256()
    for name, data in sorted(bundle.items()):
        digest.update(name.encode() + b"\0" + data)
    return f"v{version}, build {digest.hexdigest()[:12]}"


def self_update(force: bool = False) -> None:
    global _LAUNCHER_CURRENT
    local_path = os.path.abspath(__file__)
    if _in_git_work_tree(local_path) and not force:
        return
    try:
        bundle = _fetch_update_bundle()
        changed = _install_update_bundle(bundle)
    except (OSError, ValueError) as error:
        print(dim(f"note: couldn't check or install launcher updates ({error}); using the installed copy."), file=sys.stderr)
        return
    _LAUNCHER_CURRENT = True
    if "common.py" in changed:
        _exec([sys.executable, local_path] + sys.argv[1:])


def cmd_update(force: bool = False) -> None:
    """Refresh all launcher files, including same-version join and UI changes."""
    global _LAUNCHER_CURRENT
    local_path = os.path.abspath(__file__)
    if _in_git_work_tree(local_path) and not force:
        print(dim("This is a git checkout, not an installed copy."))
        print(dim("Update with `git pull`, or pass --force-update to override."))
        return
    print(dim("Checking for launcher updates..."))
    try:
        bundle = _fetch_update_bundle()
        changed = _install_update_bundle(bundle)
    except (OSError, ValueError) as error:
        print(red(f"✗ Could not update the launcher: {error}"), file=sys.stderr)
        sys.exit(1)
    _LAUNCHER_CURRENT = True
    label = _bundle_label(bundle)
    if changed:
        print(blue("✓") + f" Updated launcher ({label}): " + ", ".join(changed))
        print(dim("Run `common join` again to use the update. Running nodes keep their current code."))
    else:
        print(blue("✓") + f" Launcher already up to date ({label})")


# --- Identity ------------------------------------------------------------

def read_identity() -> dict | None:
    try:
        return json.loads(IDENTITY_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def contributor_headers(gateway: str | None = None) -> dict:
    """The node token of the node this machine last registered, if any.

    The network answers its contributors (REQUIRE_CONTRIBUTION): a gateway
    running that policy passes a request only while the machine asking is
    also a machine donating. Harmless on open gateways, and never sent on
    direct-to-node requests (a node is a stranger's server; the token is for
    the gateway that issued it).

    Sent only to the gateway that issued it. `--gateway` points the CLI at
    someone else's server, and a credential that follows the flag would be
    handed to whoever runs it -- one flag away from leaking the token that
    controls your node. Unknown destination, no token.
    """
    identity = read_identity() or {}
    token = identity.get("node_token")
    if not token:
        return {}
    issuer = (identity.get("gateway") or "").rstrip("/")
    if gateway is not None and issuer != gateway.rstrip("/"):
        return {}
    return {"X-Common-Node-Token": token}


# --- Reporting a bad answer --------------------------------------------------
#
# The network keeps a routing embedding, the chosen node, the score and the
# timings for every request, and never the question or the answer. So when an
# answer is wrong there has been no way to say so that anyone could act on --
# retrying and hoping was the whole remedy.
#
# `common report` closes that loop. It attaches the exchange the user just had,
# shows them exactly what will leave and which gateway will receive it, and only
# then saves and sends it. `common reports` is the ledger of what was saved.
#
# The gateway half already existed and was called by nobody: POST
# /client/reports validates an id, a mode, a category, a closed reason list,
# bounded text and an optional exchange, dedupes on the id, and is readable by
# an operator at GET /admin/client-reports. This is the client that was missing.
#
# Three rules shape everything below.
#
# Saved before sent. The report is written to disk first and posted second, so a
# gateway that is down -- or refusing, or slow -- loses nothing: `common reports
# --retry` finishes the job later. `send.sent` in the file is the whole
# difference between the two states.
#
# One file per report, not a log. The id is already the gateway's primary key
# for a report, so "already saved?" is one Path.exists() and "already sent?" is
# one file read, with no scan and no append that can tear.
#
# Nothing leaves without being read first. The preview names the gateway, and
# prints the question and the answer in full. A report is the only thing in this
# CLI that sends the user's words somewhere new: the machine that answered could
# already read the question, and a report adds the gateway's operator as a
# second reader. That is a sentence to put on screen, not a line in a document.

REPORTS_DIR = INSTALL_DIR / "reports"
LAST_EXCHANGE_PATH = INSTALL_DIR / "last-exchange.json"
REPORT_SCHEMA = 1
REPORT_KEEP_DAYS = 90

# The gateway's own caps, mirrored here so a report that could not be accepted
# is caught before it is written rather than after it is refused
# (gateway/app/client_observability.py: QUESTION_MAX_CHARS, ANSWER_MAX_BYTES).
QUESTION_MAX_CHARS = 4000
ANSWER_MAX_BYTES = 32768

# Why the answer was bad. The same closed list the gateway validates against,
# duplicated on purpose: with the list in hand the CLI can say "not one of
# these" in front of the user instead of posting it and relaying a 400.
REPORT_REASONS = ("made-up", "wrong", "off-topic", "truncated", "refused",
                  "format", "slow", "other")
REPORT_CATEGORIES = ("chat", "general", "setup", "contribution", "bug")

# The gateway's id format, which is also the primary key it dedupes on. Matching
# it here means a collision -- or a typo in this file -- is caught locally.
REPORT_ID_RE = re.compile(r"^COMMON-\d{8}-\d{4}-[A-F0-9]{8}$")
UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}"
                     r"-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

# What the gateway's routing allowlist accepts, and therefore exactly what this
# client sends (`_valid_routing`, same file). Kept as a list rather than "send
# everything and let the gateway drop it" because one entry makes that
# dangerous: the routing header's `compose_reason` is a *string*, while the
# gateway expects an object there, and sending it would be a 400 rather than a
# silent drop. Everything not named here stays on this machine.
ROUTING_WIRE_NUMBERS = ("score", "candidates", "margin_over_runner_up",
                        "checks_run", "checks_failed", "disagreements",
                        "routing_ms", "ttft_ms", "total_ms")
ROUTING_WIRE_STRINGS = ("node", "topology", "aggregator")

# Report flags, and the note. `rest` is argparse.REMAINDER, so everything typed
# after the verb arrives unparsed -- that is what makes `common ask "what does
# --all do?"` work, and what makes `common report "it said Sydney" --reason
# wrong` arrive as four tokens rather than two flags.
REPORT_VALUE_FLAGS = {"--reason": "reason", "--category": "category",
                      "--rating": "rating", "--contact": "contact"}
REPORT_BOOL_FLAGS = {"--yes": "yes", "-y": "yes", "--save-only": "save_only",
                     "--json": "json"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def _as_int(value) -> int | None:
    """A header's number, or None. Never raises, deliberately.

    These run *after* the answer has been printed, on the success path. A header
    a proxy rewrote, or one the gateway sent malformed, must cost the user
    nothing -- least of all their answer, which is already on screen.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _truncate_bytes(text: str, limit: int) -> tuple[str, bool]:
    """Clip to a byte budget without splitting a character in half.

    The gateway measures the *answer* in bytes, not characters, so an answer of
    11k emoji is over the cap while looking short. Decoding with errors="ignore"
    drops the partial character the cut landed in, which is the only honest
    thing to do with it. The question is capped in characters instead -- the two
    are capped differently there, so they are clipped differently here.
    """
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text, False
    return raw[:limit].decode("utf-8", errors="ignore"), True


def _truncate_chars(text: str, limit: int) -> tuple[str, bool]:
    return (text, False) if len(text) <= limit else (text[:limit], True)


def _write_json_atomic(path: Path, payload: dict) -> Path:
    """Write through a .part file and rename. Returns where it landed.

    A report is written *before* it is sent, so a half-written file is a report
    that can never be sent and never be read. `join/runtime.py` learned the same
    lesson downloading weights; `write_identity` in join.py is not atomic and is
    the wrong model for this.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.parent / (path.name + ".part")
    with open(part, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        # Before the rename, not after: a file that is the right name but not
        # yet on the disk is worse than one that is obviously still in progress.
        os.fsync(handle.fileno())
    os.replace(part, path)
    return path


def _write_exchange_stash(payload: dict) -> None:
    """Remember the exchange just made, so it can be reported afterwards.

    Never raises, and never prints to stdout: this runs at the end of every
    `common ask`, and the caller may be parsing stdout as JSON (`common ask
    --json`). A failed write costs a report, not an answer.
    """
    record = {"schema": REPORT_SCHEMA, "created_at": _iso(_now()),
              "created_unix": int(time.time()), "client": CLIENT, **payload}
    try:
        _write_json_atomic(LAST_EXCHANGE_PATH, record)
    except OSError as e:
        print(dim(f"warning: couldn't save this exchange for reporting ({e})"),
              file=sys.stderr)


def _read_last_exchange() -> dict | None:
    try:
        record = json.loads(LAST_EXCHANGE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(record, dict) or record.get("schema") != REPORT_SCHEMA:
        return None
    return record


def _report_path(report_id: str) -> Path:
    return REPORTS_DIR / f"{report_id}.json"


def _read_report(path: Path) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return record if isinstance(record, dict) else None


def _list_reports() -> list[tuple[Path, dict]]:
    """Every stored report, newest first. An unreadable file is skipped, not
    fatal -- one truncated report must not make the rest unreachable."""
    try:
        paths = sorted(REPORTS_DIR.glob("COMMON-*.json"))
    except OSError:
        return []
    found = [(path, _read_report(path)) for path in paths]
    return sorted([(p, r) for p, r in found if r],
                  key=lambda pair: pair[1].get("created_unix") or 0, reverse=True)


def _prune_reports() -> None:
    """Drop *sent* reports past the server's own 90-day window.

    Unsent ones stay however old they are: they are the user's only copy of
    something they meant to report, and deleting them to tidy a directory would
    be the wrong trade.
    """
    cutoff = _now() - timedelta(days=REPORT_KEEP_DAYS)
    for path, record in _list_reports():
        if not (record.get("send") or {}).get("sent"):
            continue
        stamp = record.get("created_at") or ""
        if stamp and stamp < _iso(cutoff):
            try:
                path.unlink()
            except OSError:
                pass


def _new_report_id(when: datetime | None = None) -> str:
    """COMMON-YYYYMMDD-HHMM-XXXXXXXX, UTC -- the format the gateway validates.

    The tail is four random bytes rather than anything derived, because the id
    is also the server's primary key: two reports filed in the same minute are
    distinct reports, and the gateway dedupes on exactly this string. Four bytes
    is 1 in 4 billion per minute, so the loop below exists to make a local
    collision impossible by construction rather than improbable. Sixteen
    consecutive collisions means the filesystem is lying, and the last candidate
    is returned so the gateway -- not this loop -- has the final say.
    """
    stamp = when or _now()
    candidate = ""
    for _ in range(16):
        candidate = (f"COMMON-{stamp:%Y%m%d}-{stamp:%H%M}-"
                     f"{secrets.token_hex(4).upper()}")
        if not _report_path(candidate).exists():
            return candidate
    return candidate


def _platform_id() -> str:
    system = platform.system()
    return "win32" if system == "Windows" else system.lower()


def _arch_id() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "x64"
    if machine in ("arm64", "aarch64"):
        return "arm64"
    if machine in ("i386", "i686", "x86"):
        return "ia32"
    return machine


def _diagnostics(stash: dict) -> dict:
    """What is attached without being typed: which client, where, how slow.

    Every key here is on the gateway's allowlist, which is what stops this from
    quietly becoming a second, unreviewed copy of the user's machine -- anything
    the gateway does not recognise is dropped by `sanitise()` there. No
    hostname, no paths, no username, no identity. The user still sees this list
    in the preview, because "diagnostics" is not a word that explains itself.

    Only keys known to survive that allowlist are sent, and the rule is worth
    stating because it bit once already: `routingMs` was here and the gateway
    dropped it silently, since its NUMBERS set has `ttftMs` and `totalMs` and no
    routing time. Routing time is not lost -- it is on the routing object, as
    `routing_ms` -- so this is not redundant-but-harmless, it is the second copy
    of a fact, in the half of the payload where things disappear without saying
    so. What is here is exactly what comes out the other end.
    """
    timings = stash.get("timings") or {}
    out: dict = {"version": VERSION, "platform": _platform_id(),
                 "arch": _arch_id()}
    for source, target in (("ttft_ms", "ttftMs"), ("total_ms", "totalMs")):
        value = _as_int(timings.get(source))
        if value is not None:
            out[target] = value
    return out


def _default_report_text(reason: str | None) -> str:
    return f"reported a bad answer ({reason})" if reason else "reported a bad answer"


def _fmt_age(seconds: float) -> str:
    if seconds < 90:
        return f"{int(seconds)}s ago"
    if seconds < 5400:
        return f"{int(seconds / 60)}m ago"
    if seconds < 86400 * 2:
        return f"{int(seconds / 3600)}h ago"
    return f"{int(seconds / 86400)}d ago"


def _parse_report_flags(rest: list[str]) -> tuple[str, dict, str | None]:
    """Split `common report`'s arguments into (note, options, error).

    Flags are picked out by whole-token match, `--flag=value` included, and the
    leftovers are joined back into the note. The cost is the one `common peers`
    already lives with: a literal `--reason` *inside* a note has to be quoted
    (`common report "I typed --reason"`), or it is read as the flag. Nothing
    here can tell the two apart, and guessing which one the user meant would be
    worse than the rule.
    """
    opts: dict = {name: None for name in REPORT_VALUE_FLAGS.values()}
    opts.update({name: False for name in ("yes", "save_only", "json")})
    note: list[str] = []
    tokens = list(rest or [])
    index = 0
    while index < len(tokens):
        token = tokens[index]
        name, _, inline = token.partition("=")
        if name in REPORT_VALUE_FLAGS:
            if inline:
                opts[REPORT_VALUE_FLAGS[name]] = inline
            elif index + 1 < len(tokens):
                opts[REPORT_VALUE_FLAGS[name]] = tokens[index + 1]
                index += 1
            else:
                return "", opts, f"{name} needs a value"
        elif token in REPORT_BOOL_FLAGS:
            opts[REPORT_BOOL_FLAGS[token]] = True
        else:
            note.append(token)
        index += 1
    return " ".join(note), opts, None


def _merge_report_options(opts: dict, args) -> dict:
    """Union the flags found after the verb with the ones argparse parsed.

    Both positions have to work. `common report "x" --reason wrong` is how it
    reads to type, and `common --reason wrong report "x"` is what argparse can
    actually parse -- REMAINDER means only one of them reaches the parser. The
    token after the verb wins, being nearer to what the user was saying.
    """
    for name in ("reason", "category", "rating", "contact"):
        if opts.get(name) is None:
            opts[name] = getattr(args, name, None)
    for name in ("yes", "save_only", "json"):
        opts[name] = bool(opts.get(name)) or bool(getattr(args, name, False))
    return opts


def _validate_report_options(opts: dict) -> tuple[dict, str | None]:
    """Turn raw strings into a vetted reason/category/rating/contact."""
    reason = opts.get("reason")
    if reason is not None:
        cleaned = str(reason).strip().lower().replace("_", "-").replace(" ", "-")
        if cleaned not in REPORT_REASONS:
            return opts, (f"'{reason}' is not a reason. pick one of: "
                          + ", ".join(REPORT_REASONS))
        opts["reason"] = cleaned

    category = str(opts.get("category") or "chat").strip().lower()
    if category not in REPORT_CATEGORIES:
        return opts, (f"'{category}' is not a category. pick one of: "
                      + ", ".join(REPORT_CATEGORIES))
    opts["category"] = category

    rating = opts.get("rating")
    if rating is not None:
        try:
            rating = int(str(rating).strip())
        except ValueError:
            rating = -1
        if rating not in range(1, 6):
            return opts, "rating is 1-5 (how good was the *report* experience, not the answer)"
        opts["rating"] = rating

    contact = opts.get("contact")
    if contact is not None and len(str(contact)) > 200:
        return opts, "contact is at most 200 characters"
    opts["contact"] = str(contact) if contact else None
    return opts, None


def _build_report(stash: dict, note: str, opts: dict, gateway: str) -> dict:
    question, q_cut = _truncate_chars(stash.get("question") or "", QUESTION_MAX_CHARS)
    answer, a_cut = _truncate_bytes(stash.get("answer") or "", ANSWER_MAX_BYTES)
    reason = opts.get("reason")
    return {
        "schema": REPORT_SCHEMA,
        "id": _new_report_id(),
        "created_at": _iso(_now()),
        "created_unix": int(time.time()),
        # Local only, from here to `send`. `asked_unix` is when the *answer* was
        # given rather than when the report was filed, so a stale stash can be
        # shown as stale. `_report_wire_body` builds its output field by field,
        # so none of these can reach the gateway by accident.
        "asked_unix": stash.get("created_unix"),
        "gateway": gateway,
        "client": CLIENT,
        "mode": "problem",
        "category": opts.get("category") or "chat",
        "reason": reason,
        "text": note.strip() or _default_report_text(reason),
        "rating": opts.get("rating"),
        "contact": opts.get("contact"),
        "diagnostics": _diagnostics(stash),
        "exchange": {
            "question": question,
            "question_truncated": q_cut,
            "answer": answer,
            "answer_truncated": a_cut,
            "routing": dict(stash.get("routing") or {}),
        },
        "send": {"sent": False, "attempts": 0,
                 "last_attempt_at": None, "last_error": None},
    }


def _exchange_wire(exchange: dict) -> dict:
    out = {"question": exchange.get("question") or "",
           "answer": exchange.get("answer") or ""}
    if exchange.get("answer_truncated"):
        out["answer_truncated"] = True
    routing = exchange.get("routing") or {}
    wire: dict = {}
    for key in ROUTING_WIRE_NUMBERS:
        value = routing.get(key)
        # bool is excluded deliberately: it is an int subclass, and `True` here
        # would be stored as a score of 1.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            wire[key] = value
    for key in ROUTING_WIRE_STRINGS:
        value = routing.get(key)
        if isinstance(value, str) and value:
            wire[key] = value[:200]
    panel = routing.get("panel")
    if isinstance(panel, list) and panel:
        wire["panel"] = [str(member)[:200] for member in panel][:32]
    decision = routing.get("decision_id")
    if isinstance(decision, str) and UUID_RE.fullmatch(decision):
        wire["decision_id"] = decision
    if wire:
        out["routing"] = wire
    return out


def _report_wire_body(record: dict) -> dict:
    """The exact body sent to the gateway, and the exact set of fields it keeps.

    A strict subset of the stored record. `schema`, `created_at`, `created_unix`,
    `asked_unix`, `gateway`, `client` and `send` are this machine's business, and
    the routing object is filtered down to the keys the gateway's allowlist
    accepts (see ROUTING_WIRE_*). Building it field by field rather than
    deleting from a copy is the point: a field added to the store later cannot
    reach the network without being named here first.
    """
    body = {
        "id": record.get("id"),
        "mode": record.get("mode") or "problem",
        "category": record.get("category") or "chat",
        "reason": record.get("reason"),
        "text": record.get("text") or _default_report_text(record.get("reason")),
        "rating": record.get("rating"),
        "contact": record.get("contact"),
        "diagnostics": record.get("diagnostics"),
    }
    exchange = record.get("exchange")
    if exchange:
        body["exchange"] = _exchange_wire(exchange)
    return body


def _routing_line(routing: dict) -> str:
    bits = []
    if routing.get("node"):
        bits.append(paper(str(routing["node"])))
    candidates = routing.get("candidates")
    if candidates == 1:
        bits.append(dim("the only node online"))
    elif isinstance(candidates, int) and candidates > 1:
        bits.append(dim(f"closest of {candidates}"))
    score = routing.get("score")
    if isinstance(score, float):
        bits.append(dim(f"score {score:.4f}"))
    if routing.get("topology") and routing["topology"] != "single":
        bits.append(dim(str(routing["topology"])))
    return dim("   ·   ").join(bits) if bits else dim("nothing recorded")


def _report_preview(record: dict) -> str:
    """Everything about to be sent, as one block of text.

    A pure function on purpose. The privacy lines and the named gateway are the
    part of this feature that must not quietly change, so a test can assert both
    without a terminal in the way.
    """
    exchange = record.get("exchange") or {}
    routing = exchange.get("routing") or {}
    lines = [
        "",
        paper("Report a bad answer", bold=True) + "   " + dim(record.get("id") or ""),
        dim("─" * 63),
        dim("why         ") + paper(record.get("reason") or "(none given)")
        + dim(f"   ·   {record.get('category') or 'chat'}"),
        dim("sending to  ") + paper(record.get("gateway") or "(unknown gateway)"),
        dim("decision    ") + (blue(str(routing["decision_id"]))
                               if routing.get("decision_id")
                               else dim("not recorded by the gateway")),
    ]
    # "answered by nothing recorded" reads like a failed lookup; when there is
    # no routing at all, say that there is nothing rather than nothing about a
    # node. A report filed without a decision id is still worth sending -- the
    # question and the answer are the evidence either way.
    if routing.get("node"):
        lines.append(dim("answered by ") + _routing_line(routing))
    else:
        lines.append(dim("routing     ") + dim("nothing recorded for this answer"))
    asked = _as_int(record.get("asked_unix"))
    if asked:
        age = max(time.time() - asked, 0)
        lines.append(dim("asked       ") + dim(_fmt_age(age)))
    lines += ["", dim("your question"), "  " + paper(exchange.get("question") or "")]
    lines += ["", dim("the answer")]
    answer = exchange.get("answer") or ""
    lines.append("  " + (paper(answer) if answer.strip()
                         else red("(the network returned nothing)")))
    if exchange.get("answer_truncated"):
        lines.append(comment("clipped at 32768 bytes to fit the network's limit"))
    if exchange.get("question_truncated"):
        lines.append(comment("the question was clipped at 4000 characters"))
    diagnostics = record.get("diagnostics") or {}
    attached = ", ".join(f"{k}={v}" for k, v in diagnostics.items() if v is not None)
    lines += [
        "",
        dim("your report"),
        "  " + paper(record.get("text") or ""),
        "",
        dim("Attached: the question and the answer above, the routing record, and this"),
        dim("machine's client version, platform and timings — no files, no other"),
        dim("conversations, no account."),
        dim(f"  {attached}" if attached else ""),
        "",
        dim("The machine that answered could already read your question. Sending this"),
        dim("to the gateway makes its operator a second reader, and the report is kept"),
        dim("for 90 days. Nothing else about you goes with it."),
        "",
    ]
    if asked and time.time() - asked > 3600:
        lines.append(comment("that answer is more than an hour old — check it is still"))
        lines.append(comment("the one you mean before sending."))
    return "\n".join(lines)


def _confirm(json_mode: bool) -> bool:
    """Ask on a stream a --json caller is not parsing.

    `input()` writes its prompt to stdout, which under `--json` is the app's
    parse target, so the prompt goes to stderr there and stdin is read bare. A
    closed or piped stdin raises EOFError and the answer is "no": declining is
    the default, and the default is what silence should mean.
    """
    prompt = blue("send? [y/N] ", bold=True)
    if json_mode:
        print(prompt, end="", file=sys.stderr, flush=True)
    else:
        print(prompt, end="", flush=True)
    try:
        return input().strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def _post_report(record: dict, gateway: str) -> tuple[bool, int | None, str | None]:
    """POST one report. Returns (accepted, status, error).

    Goes through `http_json`, so the report carries the same client header as
    every other gateway request, and the node token only when this is the
    gateway that issued it (`contributor_headers`) -- `--gateway` points the CLI
    at someone else's server, and a report is not worth a leaked credential.
    """
    try:
        http_json("POST", f"{gateway}/client/reports",
                  _report_wire_body(record), contributor_headers(gateway))
        return True, 200, None
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode(errors="ignore")[:300]
        except Exception:  # noqa: BLE001 - a body we cannot read is still a status
            pass
        return False, e.code, f"HTTP {e.code}{': ' + detail if detail else ''}"
    except (urllib.error.URLError, socket.timeout) as e:
        return False, None, str(e)
    except json.JSONDecodeError:
        # A 2xx that was not JSON. The connection was accepted; claiming the
        # report was received would be a guess, and the retry is free.
        return False, None, "the gateway's reply was not JSON"


def _send_report(record: dict, gateway: str, *, allow_new_id: bool = True
                 ) -> tuple[bool, int | None, str | None]:
    """Send one report and record the outcome in its own file.

    The file already exists by the time this runs, so every failure here is
    "saved, not sent" rather than lost. The status that is not a failure is 409:
    the gateway dedupes on the id, so it means the report is already in.

    The exception is a 409 on a report this machine has never once managed to
    send. That is a genuine collision on a 32-bit tail -- two people, same
    minute, same four bytes -- and the fix is a new id, tried exactly once. On
    any later attempt a 409 is the ordinary "you already sent this".
    """
    path = _report_path(record["id"])
    send = record.setdefault("send", {})
    first_ever = _as_int(send.get("attempts")) in (None, 0)
    send["attempts"] = (_as_int(send.get("attempts")) or 0) + 1
    send["last_attempt_at"] = _iso(_now())

    accepted, status, error = _post_report(record, gateway)

    if not accepted and status == 409 and first_ever and allow_new_id:
        old_path = path
        record["id"] = _new_report_id()
        path = _report_path(record["id"])
        send["attempts"] = 0
        _write_json_atomic(path, record)
        try:
            old_path.unlink()
        except OSError:
            pass
        return _send_report(record, gateway, allow_new_id=False)

    if accepted or status == 409:
        send["sent"] = True
        send["last_error"] = None
    else:
        send["last_error"] = error or f"HTTP {status}"
    _write_json_atomic(path, record)
    return accepted or status == 409, status, error


def _report_fail(as_json: bool, headline: str, detail: str) -> None:
    if as_json:
        print(json.dumps({"saved": False, "sent": False, "error": headline}))
    else:
        print(red(f"{GLYPH_FAILED} {headline}"), file=sys.stderr)
        print(comment(detail), file=sys.stderr)
    sys.exit(1)


# --- Commands ------------------------------------------------------------

def cmd_report(gateway: str, as_json: bool, rest: list[str], args) -> None:
    """Report the last network answer. Previews everything, sends nothing unseen.

    Manual only, by design: nothing in this CLI ever interrupts a user to offer
    a report. The trigger is the user deciding an answer was bad.
    """
    note, opts, error = _parse_report_flags(rest)
    opts = _merge_report_options(opts, args)
    # `as_json` is settled here rather than later because every refusal below
    # has to know about it. A `--json` caller parses stdout, so a refusal that
    # only wrote to stderr would hand it an empty stream to parse -- a failure
    # indistinguishable from the process being killed. Every exit from this
    # function goes through _report_fail or writes a result object for that
    # reason, and there is no bare `sys.exit` left in it.
    as_json = as_json or opts["json"]
    opts, error = _validate_report_options(opts) if not error else (opts, error)
    if error:
        _report_fail(as_json, error, "nothing was written and nothing was sent.")
    save_only = bool(opts["save_only"])

    stash = _read_last_exchange()
    if stash is None:
        _report_fail(as_json, "nothing to report",
                     "a report is about an answer — ask a question first: common ask \"...\"")
    if stash.get("local"):
        _report_fail(as_json, "that answer never left this machine",
                     "--local asks a model on this machine, so there is no network "
                     "answer to report. ask through the network first.")
    if not (stash.get("question") or "").strip():
        _report_fail(as_json, "the last exchange has no question in it",
                     "ask again through the network, then report that answer.")

    if not note.strip() and not opts.get("reason"):
        _report_fail(as_json, "nothing to say",
                     "give a reason (--reason made-up, wrong, off-topic, truncated, "
                     "refused, format, slow, other) or a note: common report \"it said Sydney\"")

    record = _build_report(stash, note, opts, gateway)
    print(_report_preview(record), file=sys.stderr if as_json else sys.stdout)

    # --save-only skips the prompt because there is nothing to consent to: the
    # prompt is consent to send, and nothing leaves the machine on this path.
    if not save_only and not opts["yes"] and not _confirm(as_json):
        if as_json:
            print(json.dumps({"id": record["id"], "saved": False, "sent": False,
                              "reason": "declined"}))
        else:
            print(dim("  not saved. nothing was written and nothing was sent."))
        return

    path = _report_path(record["id"])
    try:
        _write_json_atomic(path, record)
    except OSError as e:
        _report_fail(as_json, "couldn't save the report",
                     f"{path}: {e}")

    if save_only:
        if as_json:
            print(json.dumps({"id": record["id"], "saved": True, "sent": False,
                              "path": str(path)}))
        else:
            print(f"{GLYPH_DONE} " + paper("saved") + dim(f"    {path}"))
            print(dim("  → send it later:  ") + paper("common reports --retry"))
        return

    accepted, status, error = _send_report(record, gateway, allow_new_id=True)

    if accepted:
        already = "— already received" if status == 409 else ""
        if as_json:
            print(json.dumps({"id": record["id"], "saved": True, "sent": True,
                              "path": str(path), "status": status}))
        else:
            print(f"{GLYPH_DONE} " + paper("saved") + dim(f"    {path}"))
            print(f"{GLYPH_DONE} " + paper("sent") + dim(
                f"     an operator can now read this against the decision above {already}"))
        return

    # The file is already on disk, which is the point of writing first.
    if as_json:
        print(json.dumps({"id": record["id"], "saved": True, "sent": False,
                          "path": str(path), "error": error or f"HTTP {status}"}))
    else:
        print(f"{GLYPH_FORMING} " + paper("saved, not sent")
              + dim(f"    {path}"), file=sys.stderr)
        print(comment(error or f"HTTP {status}"), file=sys.stderr)
        print(dim("  → retry:  ") + paper("common reports --retry"), file=sys.stderr)
    sys.exit(1)


def cmd_reports(gateway: str, as_json: bool, rest: list[str], args) -> None:
    """What this machine has saved, and what still needs sending."""
    tokens = list(rest or [])
    as_json = as_json or "--json" in tokens
    unsent = bool(getattr(args, "unsent", False)) or "--unsent" in tokens
    retry = bool(getattr(args, "retry", False)) or "--retry" in tokens

    _prune_reports()
    records = _list_reports()

    if retry:
        waiting = [record for _, record in records
                   if not (record.get("send") or {}).get("sent")]
        if not waiting:
            print(dim("nothing waiting to send."))
            return
        sent = 0
        for record in waiting:
            accepted, status, error = _send_report(record, gateway)
            if accepted:
                sent += 1
                print(f"{GLYPH_DONE} " + paper(record["id"])
                      + dim("  sent" if status == 200 else "  already received"))
            elif status == 429:
                # Never loop on this. The bucket is 20 reports a minute, shared
                # with telemetry, and hammering it is how a client gets blocked
                # rather than served.
                print(red(f"{GLYPH_FORMING} rate-limited — the gateway takes 20 reports "
                          f"a minute. {len(waiting) - sent} still waiting."),
                      file=sys.stderr)
                break
            elif status is None or status >= 500:
                # The network is down or the gateway is unwell; the rest of the
                # queue would fail identically. Stopping is kinder than a page
                # of the same error.
                print(red(f"{GLYPH_FORMING} {record['id']}: {error or f'HTTP {status}'}"),
                      file=sys.stderr)
                print(dim(f"  {len(waiting) - sent} still waiting — retry when "
                          f"the network is back."), file=sys.stderr)
                break
            else:
                # A 4xx is this one report's problem and will not improve with
                # time, so the rest of the queue is not held hostage to it.
                print(red(f"{GLYPH_FORMING} {record['id']}: {error or f'HTTP {status}'}"),
                      file=sys.stderr)
        if sent:
            print(dim(f"  {sent} sent."))
        records = _list_reports()

    if unsent:
        records = [(path, record) for path, record in records
                   if not (record.get("send") or {}).get("sent")]

    if as_json:
        print(json.dumps([record for _, record in records], indent=2))
        return

    if not records:
        print(dim("no reports saved on this machine."))
        print(comment("report a bad answer with: common report \"what was wrong\""))
        return

    print()
    for _, record in records:
        send = record.get("send") or {}
        state = (blue("sent") if send.get("sent") else red("unsent"))
        age = _fmt_age(max(time.time() - (_as_int(record.get("created_unix")) or 0), 0))
        head = (paper(record.get("id") or "?") + "   " + dim(age)
                + "   " + dim(record.get("mode") or "problem")
                + dim("/" + (record.get("category") or "chat"))
                + "   " + dim(record.get("reason") or "no reason")
                + "   " + state)
        print(head)
        first = (record.get("text") or "").strip().splitlines()
        print(dim("  " + (first[0][:90] if first else "(no note)")))
        if not send.get("sent") and send.get("last_error"):
            print(comment(f"last attempt failed: {send['last_error']}"))
    print()
    if any(not (r.get("send") or {}).get("sent") for _, r in records):
        print(dim("  → send what's waiting:  ") + paper("common reports --retry"))
        print()



# --- The layer network ------------------------------------------------------
#
# `ask`, `status`, `peers`, `recommend`, `leave` used to talk to the gateway. The
# layer network has no gateway: a machine running `common join --network --api`
# writes a status file (commonnet/node.py) and serves an OpenAI-compatible chat
# API on loopback, and the mesh of peers is public and signed. These verbs read
# those. Nothing here contacts the gateway. COMMON_LEGACY_GATEWAY=1 (or --legacy)
# keeps the old behaviour of every verb below for anyone who still needs it.

LAYER_API_PORT = 11440
LAYER_MESH_FRESH_SECONDS = 60       # a peer record older than this is not live
LAYER_LEAVE_WAIT_SECONDS = 20
LAYER_SEEDS_URL = f"https://raw.githubusercontent.com/{REPO}/main/commonnet/networks/seeds.json"
_LEGACY_GATEWAY = [False]           # set from --legacy in main()


def _use_gateway() -> bool:
    return _LEGACY_GATEWAY[0] or os.environ.get("COMMON_LEGACY_GATEWAY", "").strip().lower() in ("1", "true", "yes")


def _layer_status_path() -> Path:
    override = os.environ.get("COMMONNET_STATUS_FILE")
    return Path(override) if override else INSTALL_DIR / "net" / "status.json"


def _pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_layer_status() -> tuple[dict | None, str]:
    """(status, health). health: absent | stopped | crashed | the node's own state (up, downloading, ...)."""
    try:
        status = json.loads(_layer_status_path().read_text())
    except (OSError, ValueError):
        return None, "absent"
    if not isinstance(status, dict) or not isinstance(status.get("state"), str):
        return None, "absent"
    if status["state"] == "stopped":
        return status, "stopped"
    if not _pid_alive(status.get("pid")):
        return status, "crashed"  # the file says it was running and the process is gone
    return status, status["state"]


def _get_json(url: str, timeout: float = 4.0):
    if url.startswith("iroh://"):
        origin, _, path = url[7:].partition("/")
        runtime = INSTALL_DIR / "runtime-venv"
        python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        source = INSTALL_DIR / "commonnet-src"
        if not python.is_file() or not source.is_dir():
            raise OSError("join the network once to install Iroh")
        code = ("import json,sys; sys.path.insert(0, sys.argv[1]); "
                "from commonnet.mesh.gossip import _request; "
                "print(json.dumps(_request('GET', sys.argv[2], sys.argv[3], None, float(sys.argv[4]))))")
        try:
            result = subprocess.run([str(python), "-c", code, str(source), "iroh://" + origin, "/" + path,
                                     str(timeout)], capture_output=True, text=True, timeout=timeout + 30, check=True)
            return json.loads(result.stdout)
        except (subprocess.SubprocessError, ValueError) as exc:
            raise OSError("Iroh seed is unavailable") from exc
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _layer_seeds() -> list[str]:
    env = os.environ.get("COMMON_LAYER_SEEDS")
    if env:
        return [s.strip().rstrip("/") for s in env.split(",") if s.strip()]
    try:
        data = _get_json(LAYER_SEEDS_URL, timeout=4)
    except (OSError, ValueError):
        return []
    return [u.rstrip("/") for u in (data.get("seeds") or []) if isinstance(u, str) and u.startswith(("http://", "https://", "iroh://"))]


def _stage_coverage(stages: list, peers: list) -> list[int]:
    out = []
    for a, b in stages:
        out.append(sum(1 for p in peers if p.get("state") == "up" and p.get("window")
                       and p["window"][0] <= a and b <= p["window"][1]))
    return out


def _mesh_snapshot() -> dict | None:
    """The network as a seed peer sees it: public, signed records. None if no seed answers."""
    now = time.time()
    for seed in _layer_seeds():
        try:
            records = _get_json(seed + "/peers").get("records") or []
            manifest = _get_json(seed + "/manifest")
        except (OSError, ValueError, AttributeError):
            continue
        stages = [[a, b] for a, b in zip(manifest["boundaries"], manifest["boundaries"][1:])]
        peers = [{"peer": r.get("peer", ""), "window": r.get("window"), "backend": r.get("backend"),
                  "state": r.get("state") if now - float(r.get("ts", 0)) <= LAYER_MESH_FRESH_SECONDS else "stale",
                  "age_s": round(max(now - float(r.get("ts", now)), 0.0), 1), "me": False}
                 for r in records if isinstance(r, dict)]
        return {"source": "mesh", "state": None, "network": manifest.get("id"),
                "model": (manifest.get("model") or {}).get("name"), "peer": None, "window": None,
                "url": seed, "api": None, "stages": stages, "coverage": _stage_coverage(stages, peers),
                "peers": peers, "error": None}
    return None


def _layer_snapshot() -> tuple[dict | None, str]:
    """(snapshot, health): this machine's own peer if one is running, else a seed's view of the network."""
    status, health = _read_layer_status()
    if status is not None and health not in ("stopped", "crashed"):
        snap = dict(status)
        snap["source"] = "node"
        return snap, health
    return _mesh_snapshot(), health


def _layer_api_base(status: dict | None) -> str:
    override = os.environ.get("COMMON_LAYER_API")
    if override:
        return override.rstrip("/")
    port = ((status or {}).get("api") or {}).get("port") or LAYER_API_PORT
    return f"http://127.0.0.1:{port}"


def _say_no_local_peer(health: str, status: dict | None) -> None:
    """One friendly explanation of why there is nothing to ask, with the one command that fixes it."""
    if health in ("downloading", "starting", "loading", "moving"):
        extra = ""
        download = (status or {}).get("download") or {}
        if health == "downloading" and download.get("total"):
            extra = f" ({100 * download.get('bytes', 0) // download['total']}%)"
        print(red(f"✗ your peer is still getting ready: {health}{extra}."), file=sys.stderr)
        print(dim("  → try again in a moment, or watch it with:  common status"), file=sys.stderr)
    elif health == "up":
        print(red("✗ your peer is running without the chat API."), file=sys.stderr)
        print(dim("  → restart it with:  common join --network --api"), file=sys.stderr)
    elif health == "crashed":
        print(red("✗ your peer stopped unexpectedly."), file=sys.stderr)
        print(dim("  → start it again:  common join --network --api"), file=sys.stderr)
    else:
        print(red("✗ no peer is running on this machine."), file=sys.stderr)
        print(dim("  → join the network and open the chat API:  common join --network --api"), file=sys.stderr)
        print(dim("  → or ask the model on this machine:        common ask \"...\" --local"), file=sys.stderr)


def _speculation_line(base: str, verbose: bool) -> str | None:
    """One line on whether the node speculated: always when it did not, only with -v when it did."""
    try:
        spec = _get_json(base + "/health", timeout=3).get("speculation")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(spec, dict):
        return None
    last = spec.get("last_request") or {}
    proposed, accepted = last.get("proposed") or 0, last.get("accepted") or 0
    if proposed:
        return f"speculation: on, accepted {accepted}/{proposed} drafted" if verbose else None
    return f"speculation: off ({last.get('reason') or spec.get('note') or 'unknown'})"


def _transport_lines(base: str, verbose: bool) -> list[str]:
    """With -v, one line per hop: direct (webrtc) or tunnel, and why a direct link is not up."""
    if not verbose:
        return []
    try:
        rows = _get_json(base + "/health", timeout=3).get("transport")
    except (OSError, ValueError, AttributeError):
        return []
    lines = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        layers = row.get("layers")
        where = f"layers {layers[0]}-{layers[1]}" if isinstance(layers, list) and len(layers) == 2 else str(row.get("hop", "hop"))
        line = f"transport {where}: {row.get('transport', 'unknown')}"
        if row.get("last_failure"):
            line += f" (direct link: {str(row['last_failure'])[:160]})"
        lines.append(line)
    return lines


def _ask_layers(question: str, model: str | None, as_json: bool, quiet: bool, verbose: bool,
                region: str | None = None, compose: str | None = None, temperature: float | None = None) -> None:
    status, health = _read_layer_status()
    base = _layer_api_base(status)
    if (region or compose) and not quiet and not as_json:
        print(comment("--region and --compose belong to the old gateway; the layer network ignores them."))

    if model:
        try:
            names = [m.get("id") for m in _get_json(base + "/v1/models", timeout=5).get("data", [])]
        except (OSError, ValueError):
            _say_no_local_peer(health, status)
            sys.exit(1)
        if model not in names:
            print(red(f"✗ this network serves {', '.join(n for n in names if n) or 'no model'}, not '{model}'."), file=sys.stderr)
            print(comment("refusing rather than silently answering with a different model."), file=sys.stderr)
            sys.exit(1)

    body = {"model": model or "auto", "messages": [{"role": "user", "content": question}], "stream": True,
            # Opt in to artifacts: the server separates blocks from prose, so content deltas stay
            # fence-free and completed artifacts arrive as {"artifact": ...} deltas. A node old
            # enough not to know the flag simply ignores it, and the model is never instructed.
            "artifacts": True,
            # Greedy by default: same answer every time, and it lets the node use speculative decoding (greedy only).
            # --temperature N (N > 0) samples instead.
            "temperature": 0 if temperature is None else temperature}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.monotonic()
    try:
        resp = opener.open(req, timeout=REQUEST_TIMEOUT_SECONDS)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="ignore")
        try:
            detail = json.loads(detail)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        print(red("✗ the network couldn't answer that."), file=sys.stderr)
        print(comment(detail), file=sys.stderr)
        if e.code == 503:
            print(dim("  → more peers may be needed, or your peer is still loading; retry in a moment"), file=sys.stderr)
        sys.exit(1)
    except (urllib.error.URLError, OSError):
        _say_no_local_peer(health, status)
        sys.exit(1)

    snap = status or {}
    peer_id = snap.get("peer") or None
    n_peers = sum(1 for p in snap.get("peers") or [] if p.get("state") == "up")
    if not quiet and not as_json:
        where = f"{n_peers} peer(s) online" if n_peers else "the layer network"
        print(f"{GLYPH_ROUTE} answered by   {blue('the layer network')}   ·   {where}")
        print(GLYPH_RECV + dim(" streaming"))
        print()

    full: list[str] = []
    ttft_ms: int | None = None
    stream_done = False
    with resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                stream_done = True
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if chunk.get("error"):
                print(red("✗ the answer stream failed."), file=sys.stderr)
                print(comment(str((chunk["error"] or {}).get("message") or chunk["error"])), file=sys.stderr)
                sys.exit(1)
            delta = (chunk.get("choices") or [{}])[0].get("delta", {})
            piece = delta.get("content")
            if piece:
                if ttft_ms is None:
                    ttft_ms = int((time.monotonic() - start) * 1000)
                if as_json:
                    print(json.dumps({"delta": piece}), flush=True)
                else:
                    print(paper(piece), end="", flush=True)
                full.append(piece)
            art = delta.get("artifact")
            if isinstance(art, dict):
                if as_json:
                    print(json.dumps({"artifact": art}), flush=True)
                else:
                    title = str(art.get("title") or art.get("id") or "untitled")
                    print(f"\n{GLYPH_DONE} {paper('artifact: “' + title + '”')} "
                          + dim(f"({art.get('type')}) — renders in the chat page at {base}/"))
                # Re-fenced into the recorded answer so the stash shows what the model built.
                full.append(f"\n\n```common-artifact\n{json.dumps(art)}\n```\n")
            art_err = delta.get("artifact_error")
            if isinstance(art_err, dict):
                why = "; ".join(str(e) for e in art_err.get("errors") or []) or "unknown error"
                if as_json:
                    print(json.dumps({"artifact_error": art_err}), flush=True)
                elif not quiet:
                    print(f"\n{GLYPH_FAILED} {red('an artifact the network built did not validate')}"
                          + dim(f" ({why}); nothing was rendered."), file=sys.stderr)
                full.append(f"\n(the network produced an artifact here that did not validate: {why})\n")
    if not stream_done:
        print(red("✗ the answer stream ended before it was complete."), file=sys.stderr)
        print(comment("a peer may have dropped out mid-answer; retry the question."), file=sys.stderr)
        sys.exit(1)
    if not as_json:
        print()
    total_ms = int((time.monotonic() - start) * 1000)

    answer = "".join(full)
    output_tokens, tok_s = _output_rate(answer, total_ms, ttft_ms)
    answer_text, answer_truncated = _truncate_bytes(answer, ANSWER_MAX_BYTES)
    _write_exchange_stash({
        "local": False, "gateway": None, "network": "layers",
        "question": question, "answer": answer_text, "answer_truncated": answer_truncated,
        "request": {"region": region, "node": None, "model": model, "compose": compose},
        "timings": {"routing_ms": None, "ttft_ms": ttft_ms, "total_ms": total_ms, "tok_s": tok_s, "output_tokens_estimate": output_tokens},
        "routing": {"topology": "layers", "peer": peer_id, "peers_online": n_peers},
    })

    if as_json:
        # The same keys the gateway path printed, so a consumer written against it keeps working. What the layer
        # network has no meaning for (a routing score, a panel) is null.
        print(json.dumps({
            "answer": answer, "node": peer_id or "layer-network", "score": None,
            "latency_ms": total_ms, "routing_ms": None, "ttft_ms": ttft_ms, "total_ms": total_ms,
            "tok_s": tok_s, "output_tokens_estimate": output_tokens,
            "topology": "single", "network": "layers", "panel": None, "aggregator": None,
            "compose_reason": None, "candidates": n_peers or None, "margin_over_runner_up": None,
            "checks_run": None, "checks_failed": None, "disagreements": None,
        }))
        return
    if not quiet:
        print()
        print(dim("─" * 63))
        print(dim(f"served by   the layer network" + (f"   ·   via peer {peer_id[:8]}" if peer_id else "")))
        parts = []
        if ttft_ms is not None:
            parts.append(f"first token {_fmt_ms(ttft_ms)}")
        parts.append(f"total {_fmt_ms(total_ms)}")
        if tok_s is not None:
            parts.append(f"~{tok_s:g} tok/s")
        parts.append(f"latency {total_ms}ms")
        print(dim("   ·   ".join(parts)))
        line = _speculation_line(base, verbose)
        if line:
            print(dim(line), file=sys.stderr)
        for tline in _transport_lines(base, verbose):
            print(dim(tline), file=sys.stderr)


def cmd_ask(gateway: str, question: str, region: str | None, model: str | None,
            local: bool, as_json: bool, quiet: bool, verbose: bool,
            compose: str | None = None, temperature: float | None = None) -> None:
    if not local and not _waitlist_ready(as_json):
        raise SystemExit(2)
    if local:
        _ask_local(question, model, as_json, quiet)
    elif _use_gateway():
        _cmd_ask_gateway(gateway, question, region, model, local, as_json, quiet, verbose, compose=compose)
    else:
        _ask_layers(question, model, as_json, quiet, verbose, region=region, compose=compose, temperature=temperature)


def _stage_bar(count: int, width: int = 10) -> str:
    return "█" * min(count, width) + "░" * (width - min(count, width))


def cmd_status(gateway: str, as_json: bool) -> None:
    if not _waitlist_ready(as_json):
        return
    if _use_gateway():
        _cmd_status_gateway(gateway, as_json)
        return
    snap, health = _layer_snapshot()
    here = snap is not None and snap.get("source") == "node"
    if as_json:
        out = {"joined": here, "health": health}
        if snap:
            out.update({k: snap.get(k) for k in ("source", "state", "network", "model", "peer", "window", "url", "api",
                                                 "stages", "coverage", "peers", "error")})
        print(json.dumps(out))
        return
    if not here:
        if health == "crashed":
            print(red("your peer stopped unexpectedly."))
            print(dim("  → start it again:  common join --network --api"))
        else:
            print(dim("this machine is not on the layer network."))
            print(dim("  → common join --network --api"))
        if snap:
            print()
            _print_coverage(snap)
        return
    window = snap.get("window")
    print(f"peer  {paper((snap.get('peer') or '')[:8], bold=True)}   ·   {snap.get('state')}   ·   {snap.get('model') or 'model'}\n")
    if window:
        print(dim(f"layers          {window[0]}–{window[1]} ({snap.get('backend')}, {snap.get('gib')} GiB offered)"))
    download = snap.get("download")
    if download and download.get("total"):
        print(dim(f"downloading     {100 * download.get('bytes', 0) // download['total']}%"))
    if snap.get("url"):
        print(dim(f"address         {snap['url']}"))
        print(dim(f"friends can join through you:  common join --network {snap['url']}"))
    api = snap.get("api")
    if api:
        print(dim(f"chat API        127.0.0.1:{api.get('port')}  ({'ready' if api.get('ready') else 'loading'})"))
    if snap.get("error"):
        print(red(snap["error"]))
    print()
    _print_coverage(snap)


def _print_coverage(snap: dict) -> None:
    stages, coverage = snap.get("stages") or [], snap.get("coverage") or []
    peers = [p for p in snap.get("peers") or [] if p.get("state") == "up"]
    print(dim(f"{len(peers)} peer(s) online   ·   coverage by layers"))
    for (a, b), n in zip(stages, coverage):
        mark = GLYPH_DONE if n else GLYPH_FAILED
        print(f"  {mark} {a:>3}–{b:<3} {paper(_stage_bar(n))}  {dim(str(n) + ' peer(s)')}")


def cmd_peers(gateway: str, as_json: bool, show_all: bool = False) -> None:
    if _use_gateway():
        _cmd_peers_gateway(gateway, as_json, show_all)
        return
    snap, health = _layer_snapshot()
    peers = (snap or {}).get("peers") or []
    live = [p for p in peers if p.get("state") == "up"]
    shown = peers if show_all else live
    if as_json:
        print(json.dumps(shown))
        return
    if snap is None:
        print(dim("no peers reachable: no peer here and no seed answered."))
        print(dim("  → common join --network --api"))
        return
    if not shown:
        print(dim("nothing answering right now."))
        print(dim("  → common join --network --api"))
        return
    print(dim(f"{len(shown)} peer(s)   ·   {len(live)} answering\n"))
    for p in shown:
        w = p.get("window")
        badge = GLYPH_DONE if p.get("state") == "up" else GLYPH_FORMING
        name = (p.get("peer") or "")[:8] + ("  (you)" if p.get("me") else "")
        print(f"{badge}  {paper(name) if p.get('state') == 'up' else dim(name)}")
        print(dim(f"   layers {w[0]}–{w[1]}" if w else "   no layers yet") + dim(f"   ·   {p.get('backend') or '?'}   ·   {p.get('state')}   ·   seen {p.get('age_s', 0):.0f}s ago"))
    if not show_all and len(peers) > len(live):
        print()
        print(comment(f"{len(peers) - len(live)} more not serving (loading, leaving, or silent)."))
        print(dim("  → common peers --all"))


def cmd_recommend(gateway: str, as_json: bool, machines: int, ram_gb: float) -> None:
    if _use_gateway():
        _cmd_recommend_gateway(gateway, as_json, machines, ram_gb)
        return
    snap, _ = _layer_snapshot()
    stages, coverage = (snap or {}).get("stages") or [], (snap or {}).get("coverage") or []
    ranked = sorted(zip(stages, coverage), key=lambda sc: (sc[1], sc[0][0]))
    if as_json:
        print(json.dumps({"stages": [{"layers": list(s), "peers": n} for s, n in zip(stages, coverage)],
                          "most_needed": list(ranked[0][0]) if ranked else None}))
        return
    if not ranked:
        print(dim("can't see the network right now, so there is nothing to recommend."))
        print(dim("  → common join --network    (it picks the layers the network needs most)"))
        return
    print(dim("the thinnest parts of the model right now\n"))
    for (a, b), n in ranked[:max(1, machines)]:
        print(f"  layers {a}–{b}   {paper(_stage_bar(n))}   {dim(str(n) + ' peer(s)')}")
    print()
    print(comment("you don't pick: `common join --network` takes the part the network needs most that fits your memory."))


def cmd_demand(gateway: str, as_json: bool) -> None:
    if _use_gateway():
        _cmd_demand_gateway(gateway, as_json)
        return
    if as_json:
        print(json.dumps({}))
        return
    print(dim("the layer network has no central request log, so there is no demand chart."))
    print(dim("  → what it does need:  common recommend"))


def cmd_contrib(gateway: str, as_json: bool) -> None:
    if _use_gateway():
        _cmd_contrib_gateway(gateway, as_json)
        return
    if as_json:
        print(json.dumps({"requests_served": None, "ok": None}))
        return
    print(dim("the layer network doesn't count requests: nothing central sees who asked what."))
    print(dim("  → what your peer is doing now:  common status"))


def _stop_layer_peer() -> bool:
    """Ask this machine's running peer to leave (SIGINT, as Ctrl+C would). True if there was one."""
    status, health = _read_layer_status()
    if status is None or health in ("stopped", "crashed", "absent"):
        return False
    pid = status.get("pid")
    print(dim("asking your peer to leave the network cleanly..."))
    try:
        if os.name == "nt":
            import subprocess
            subprocess.run(["taskkill", "/PID", str(pid)], capture_output=True)
        else:
            os.kill(pid, signal.SIGINT)
    except (ProcessLookupError, PermissionError, OSError) as e:
        print(red(f"✗ couldn't signal the peer ({e})."), file=sys.stderr)
        return True
    deadline = time.time() + LAYER_LEAVE_WAIT_SECONDS
    while time.time() < deadline:
        _, now = _read_layer_status()
        if now in ("stopped", "crashed") or not _pid_alive(pid):
            print(f"{GLYPH_DONE} done. your peer left; the network re-routes around it.")
            return True
        time.sleep(0.5)
    print(comment("the peer is still shutting down; it will finish on its own."))
    return True


def cmd_leave(gateway: str) -> None:
    if _use_gateway() or not _stop_layer_peer():
        _cmd_leave_legacy(gateway)
        return
    # A background service would start the peer again; remove it as well.
    join_py = INSTALL_DIR / "join.py"
    if join_py.exists():
        import subprocess
        result = subprocess.run([sys.executable, str(join_py), "--no-update", "--remove-permanent"], capture_output=True, text=True)
        if result.returncode == 0 and "Removed" in result.stdout:
            print(f"{GLYPH_DONE} the background service was removed too.")


def _cmd_ask_gateway(gateway: str, question: str, region: str | None, model: str | None,
            local: bool, as_json: bool, quiet: bool, verbose: bool,
            compose: str | None = None) -> None:
    if local:
        _ask_local(question, model, as_json, quiet)
        return

    node_override = None
    if model:
        try:
            nodes = http_json("GET", f"{gateway}/nodes")
        except (urllib.error.URLError, socket.timeout) as e:
            print(red(f"✗ can't reach the network."), file=sys.stderr)
            print(comment(f"{e}"), file=sys.stderr)
            sys.exit(1)
        match = next((n for n in nodes if n["healthy"] and n["model_name"] == model), None)
        if not match:
            print(red(f"✗ no healthy node is currently serving '{model}'."), file=sys.stderr)
            print(comment("refusing rather than silently rerouting to a different model."), file=sys.stderr)
            print(dim("  → see what's available:   common peers"), file=sys.stderr)
            sys.exit(1)
        node_override = match["name"]

    if not quiet:
        print(dim("plotting request into vector space"))

    body = {"model": "auto", "messages": [{"role": "user", "content": question}], "stream": True}
    headers = {"Content-Type": "application/json"}
    if region:
        headers["X-Common-Region"] = region
    if node_override:
        headers["X-Common-Node"] = node_override
    if compose:
        headers["X-Common-Compose"] = compose
    headers.update(gateway_headers(contributor_headers(gateway)))

    req = urllib.request.Request(f"{gateway}/v1/chat/completions", data=json.dumps(body).encode(), headers=headers, method="POST")
    start = time.monotonic()
    # See REQUEST_TIMEOUT_SECONDS: longer than the gateway's read timeout on
    # purpose, so the gateway's explanation is what the user sees.
    try:
        resp = urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="ignore")
        print(red("✗ the network couldn't answer that."), file=sys.stderr)
        print(comment(f"{e.code}: {detail}"), file=sys.stderr)
        if e.code == 401:
            print(comment("this gateway answers its contributors — join a machine first:"), file=sys.stderr)
            print(dim("  → common join            (donate this machine, then ask from it)"), file=sys.stderr)
            print(dim("  → common ask \"...\" --local  (ask the model on this machine)"), file=sys.stderr)
        if e.code == 429:
            print(comment("you're asking faster than a contributor's machine can serve — wait a moment and retry."), file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(red("✗ can't reach the network."), file=sys.stderr)
        print(comment("you're offline, or no peers are up in your region."), file=sys.stderr)
        print(dim(f"  → retry:            common ask \"{question}\" --retry"), file=sys.stderr)
        print(dim("  → run local only:   common ask \"...\" --local"), file=sys.stderr)
        sys.exit(1)

    # Three separate clocks, because conflating them is how "routed in 54346ms"
    # got printed for a request that routed in about ten milliseconds.
    #
    # Note what the client cannot separate on its own: time-to-response-headers
    # is the gateway's routing PLUS the node accepting the connection, and a
    # cold model sends no headers until it has loaded the weights. So the
    # gateway reports its own share in a header, and the client takes the rest
    # from its own clock:
    #
    #   routing_ms  the gateway's share, reported by the gateway in a header
    #   ttft_ms     time to the first token of the answer (model load + prompt)
    #   total_ms    time to the last token
    #
    # A cold 7B on a 16GB laptop is ~57s of model load. That 57s belongs to the
    # node, and it lands in ttft_ms where it can be seen and acted on, rather
    # than being reported as a slow router.
    route_hdr = resp.headers.get("X-Common-Route-Ms")
    routing_ms = int(route_hdr) if (route_hdr or "").isdigit() else None

    node_name = resp.headers.get("X-Common-Node")
    score = resp.headers.get("X-Common-Score")
    topology = resp.headers.get("X-Common-Topology", "single")
    candidates_hdr = resp.headers.get("X-Common-Candidates")
    margin_hdr = resp.headers.get("X-Common-Margin")
    panel = resp.headers.get("X-Common-Panel")
    aggregator = resp.headers.get("X-Common-Aggregator")
    compose_reason = resp.headers.get("X-Common-Compose-Reason")
    checks = resp.headers.get("X-Common-Checks")
    checks_failed = resp.headers.get("X-Common-Checks-Failed")
    disagreements = resp.headers.get("X-Common-Disagreements")
    # The gateway's own row id for this decision. Not shown, not interpreted --
    # carried, so that a report about this answer can be joined to the routing
    # the gateway already recorded and the user never had to send.
    decision_id = resp.headers.get("X-Common-Decision-Id")

    if not quiet and not as_json:
        if topology == "panel" and panel:
            # The one thing worth showing plainly: this answer came from more
            # than one machine. It is the entire difference between this and a
            # chat window, and it should not be something you have to run
            # `curl -i` to notice.
            members = [p.strip() for p in panel.split(",") if p.strip()]
            print(f"{GLYPH_ROUTE} {blue(str(len(members)), bold=True)} specialists answering in parallel")
            for m in members:
                print(dim(f"     ├─ {m}"))
            print(dim(f"     └─ {aggregator or 'unknown'} ") + comment("combining"))
            if checks and int(checks) > 0:
                failed = int(checks_failed or 0)
                if failed:
                    print(f"     {GLYPH_FORMING} " + red(f"{failed} of {checks} calculations were wrong")
                          + comment(" — recomputed and corrected"))
                else:
                    print(dim(f"     · {checks} calculations independently recomputed, all correct"))
            if disagreements and int(disagreements) > 0:
                print(f"     {GLYPH_FORMING} " + comment(f"{disagreements} figure(s) the specialists disagreed on"))
            print()
        elif topology == "degraded" and panel:
            print(f"{GLYPH_ROUTE} a panel was selected but only {blue(node_name or 'one node')} answered")
            print(comment("passing its answer through unaggregated."))
            print()
        else:
            # Deliberately NOT "0.59 match".
            #
            # That number was the blended routing score, and it does not
            # measure whether the network can answer you. Measured against the
            # live gateway with one node: a poem scored 0.5856, the gibberish
            # "asdfgh qwerty zxcvbn" scored 0.5781, and a genuine Python
            # question scored 0.5741. Gibberish outranked real questions.
            # Printing that as a "match" percentage tells the user the network
            # assessed their request and was reasonably confident, which is
            # false in a way they cannot detect.
            #
            # So show only what is true: which node answered, and how many it
            # was chosen from. The raw score stays available under -v for
            # debugging, where its meaning is understood.
            try:
                n_candidates = int(candidates_hdr) if candidates_hdr else 0
            except ValueError:
                n_candidates = 0

            if score == "forced":
                detail = "   ·   you asked for this one"
            elif n_candidates > 1:
                detail = f"   ·   closest of {n_candidates} nodes"
            elif n_candidates == 1:
                detail = "   ·   the only node online"
            else:
                detail = ""

            print(f"{GLYPH_ROUTE} answered by   {blue(node_name or 'unknown')}{detail}")

            # A one-node network has no routing to speak of, and saying so is
            # more honest than any number. Not when the node was forced,
            # though -- then the user made the choice and does not need telling
            # there was none to make.
            if n_candidates == 1 and score != "forced":
                print(comment("with one node there is no choice to make — it answers everything."))

            if verbose:
                if score not in (None, "forced"):
                    print(comment(f"routing score {score} (similarity+cost+latency, not a relevance measure)"))
                if margin_hdr:
                    print(comment(f"beat the runner-up by {margin_hdr}"))
                if compose_reason:
                    print(comment(f"not composed: {compose_reason}"))
        print(GLYPH_RECV + dim(" streaming"))
        print()

    # Streamed to stdout as it arrives when `--json` asks for a single node's
    # own answer: a line per delta, `{"delta": "..."}`, flushed immediately so a
    # reader watching the pipe sees each token the moment this process does. A
    # panel or a composed answer is deliberately excluded -- see the header on
    # `_sse_from_text` in the gateway: that text was synthesised whole before
    # the first byte went out, so chunking it here would be inventing a
    # generation that never happened, out of an answer that was never streamed
    # to begin with. Checked once, before the loop starts reading the body,
    # because `topology` does not change mid-response.
    stream_json = as_json and topology == "single"
    full = []
    ttft_ms: int | None = None
    stream_done = False
    with resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                stream_done = True
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            delta = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
            if delta:
                if ttft_ms is None:
                    ttft_ms = int((time.monotonic() - start) * 1000)
                if stream_json:
                    print(json.dumps({"delta": delta}), flush=True)
                    full.append(delta)
                elif as_json:
                    full.append(delta)
                else:
                    print(paper(delta), end="", flush=True)
                    full.append(delta)
    if not stream_done:
        # EOF is not a successful completion. In particular, a contributor
        # process can disappear mid-generation and leave a plausible-looking
        # partial answer on stdout. The desktop treats a nonzero CLI exit as
        # an interrupted request and discards those streamed deltas.
        print(red("✗ the answer stream ended before it was complete."), file=sys.stderr)
        print(comment("the contributing runtime or network connection may have stopped; retry the question."),
              file=sys.stderr)
        sys.exit(1)
    if not as_json:
        print()

    latency_ms = int((time.monotonic() - start) * 1000)

    # Stash the exchange for `common report`. Deliberately *before* the `--json`
    # branch below: the desktop app runs `common ask --json` for every question,
    # so a stash that only happened on the human path would mean the app could
    # never report anything. The write is swallowed and prints to stderr only,
    # because stdout is that branch's JSON and a stray line corrupts it.
    #
    # Normalised fields, never the raw header map: that carries Set-Cookie,
    # CDN noise and server banners, and this file is one the user may open.
    answer = "".join(full)
    output_tokens, tok_s = _output_rate(answer, latency_ms, ttft_ms)
    answer_text, answer_truncated = _truncate_bytes(answer, ANSWER_MAX_BYTES)
    routing = {k: v for k, v in {
        "node": node_name,
        "score": _as_float(score),
        "forced": score == "forced",
        "topology": topology,
        "candidates": _as_int(candidates_hdr),
        "margin_over_runner_up": _as_float(margin_hdr),
        "panel": [p.strip() for p in panel.split(",") if p.strip()] if panel else None,
        "aggregator": aggregator,
        "compose_reason": compose_reason,
        "checks_run": _as_int(checks),
        "checks_failed": _as_int(checks_failed),
        "disagreements": _as_int(disagreements),
        "routing_ms": routing_ms,
        "decision_id": decision_id,
    }.items() if v is not None and v != []}
    _write_exchange_stash({
        "local": False,
        "gateway": gateway,
        "question": question,
        "answer": answer_text,
        "answer_truncated": answer_truncated,
        "request": {"region": region, "node": node_override, "model": model,
                    "compose": compose},
        "timings": {"routing_ms": routing_ms, "ttft_ms": ttft_ms,
                    "total_ms": latency_ms, "tok_s": tok_s,
                    "output_tokens_estimate": output_tokens},
        "routing": routing,
    })

    if as_json:
        print(json.dumps({
            "answer": answer, "node": node_name, "score": score,
            # `latency_ms` is the whole request, kept under its old name so
            # existing consumers keep working -- it was always this. The three
            # numbers below it are the ones that actually locate a slowdown.
            "latency_ms": latency_ms,
            "tok_s": tok_s,
            "output_tokens_estimate": output_tokens,
            "routing_ms": routing_ms,
            "ttft_ms": ttft_ms,
            "total_ms": latency_ms,
            "topology": topology,
            "panel": [p.strip() for p in panel.split(",")] if panel else None,
            "aggregator": aggregator,
            "compose_reason": compose_reason,
            "candidates": int(candidates_hdr) if candidates_hdr else None,
            "margin_over_runner_up": float(margin_hdr) if margin_hdr else None,
            "checks_run": int(checks) if checks else None,
            "checks_failed": int(checks_failed) if checks_failed else None,
            "disagreements": int(disagreements) if disagreements else None,
        }))
        return

    if not quiet:
        print()
        print(dim("─" * 63))
        model_bit = f" ({model})" if model else ""
        if topology == "panel" and panel:
            n = len([p for p in panel.split(",") if p.strip()])
            print(dim(f"composed by   {n} specialists + {aggregator}"))
        else:
            print(dim(f"served by   {node_name}{model_bit}"))
        # Just the routing facts. What is and isn't stored is a standing
        # property of the network, not news about this request -- it lives in
        # `common privacy` and the README, where it can be read once.
        #
        # Three numbers, not one. This line used to read
        # "routed in 54346ms", which was false: the clock it printed started
        # before the request was sent and stopped after the last token, so a
        # cold 7B loading its weights for ~57s was reported as slow *routing*.
        # Routing is the gateway picking a node, and it is tens of
        # milliseconds. The 57s is the node loading a model, and it belongs on
        # the line that says so -- that is the number that tells you whether to
        # warm the node or wait.
        parts = []
        if routing_ms is not None:
            parts.append(f"routed in {_fmt_ms(routing_ms)}")
        if ttft_ms is not None:
            # First token, measured from send. Includes the routing above plus
            # the node's model load, which is why it dwarfs it on a cold node.
            parts.append(f"first token {_fmt_ms(ttft_ms)}")
        parts.append(f"total {_fmt_ms(latency_ms)}")
        if tok_s is not None:
            parts.append(f"~{tok_s:g} tok/s")
        parts.append(f"latency {latency_ms}ms")
        print(dim("   ·   ".join(parts)))
        if ttft_ms is not None and routing_ms is not None and ttft_ms > 5000:
            # Above a few seconds, essentially all of the wait is the node
            # getting its model into memory -- worth saying once, where the
            # user is looking, because it is the difference between a network
            # that is slow and a network that is cold.
            print(comment(f"   {_fmt_ms(max(ttft_ms - routing_ms, 0))} of that was "
                          f"{node_name or 'the node'} loading its model — the next one is fast."))
        if verbose:
            print(dim(f"  score: {score}"))
            if compose_reason:
                print(dim(f"  topology: {topology} — {compose_reason}"))


def _ask_local(question: str, model: str | None, as_json: bool, quiet: bool) -> None:
    """Ask the model on this machine.

    Against the model backend, and not the worker sitting in front of it. The
    worker demands the gateway's worker token -- a credential issued for talking
    to the network -- and this is the one path whose entire promise is that the
    network is not involved. The backend binds 127.0.0.1 and asks for no
    credential, which makes it both the honest target and the reachable one.

    This used to talk to Ollama on 11434. Common no longer installs Ollama: the
    model a machine serves is a .gguf file that join.py fetched, served by
    llama.cpp. "Ask locally" still means "ask the model on this machine" -- only
    the thing answering has changed.

    Both routes being OpenAI-shaped is why this is a port and a listing and not
    a rewrite: /v1/models and /v1/chat/completions are the same two endpoints
    the worker and the gateway speak.
    """
    try:
        listing = http_json("GET", f"{LLAMA_URL}/v1/models", timeout=5, client=False)
    except (urllib.error.URLError, socket.timeout):
        print(red("✗ this machine isn't serving a model."), file=sys.stderr)
        print(comment("a model is up only while `common serve` or `common join` is running."), file=sys.stderr)
        print(dim("  → start serving:   common serve"), file=sys.stderr)
        sys.exit(1)
    names = [m["id"] for m in listing.get("data", []) if m.get("id")]
    if not names:
        print(red("✗ the model backend is up but has no model loaded."), file=sys.stderr)
        print(comment("start serving again so it loads one."), file=sys.stderr)
        sys.exit(1)
    chosen = model or names[0]
    if not quiet:
        print(dim(f"asking {chosen} locally (never leaves this machine)"))

    # Streamed, not buffered. This used to send stream=False and print the
    # finished answer in one go, which on a 16GB laptop meant a blank screen
    # for the entire generation -- and this is the path `ask` *recommends* when
    # the network can't be reached ("run local only: common ask --local"), so
    # the slowest route through the tool was also the silent one. The backend
    # streams SSE natively; there was never a reason to wait for the last token
    # before showing the first.
    #
    # No gateway_headers here, deliberately: --local promises the prompt never
    # leaves this machine, so nothing about the network is attached to it.
    #
    # And no keep_alive, which Ollama needed and this does not. Ollama's idle
    # unload was a per-request instruction; llama.cpp's is a property of the
    # process, set once at launch (`--sleep-idle-seconds 1800` in join.py), so
    # there is nothing for a single request to ask for. Sending the field here
    # would not error -- it would be silently ignored, which is worse.
    body = {"model": chosen, "messages": [{"role": "user", "content": question}], "stream": True}
    req = urllib.request.Request(
        f"{LLAMA_URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # Same headroom as `ask` (see REQUEST_TIMEOUT_SECONDS), minus the gateway
    # reasoning: a local call has nothing in front of it but the model backend.
    start = time.monotonic()
    try:
        resp = urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS)
    except urllib.error.HTTPError as e:
        print(red(f"✗ local request failed: {e.code}: {e.read().decode(errors='ignore')[:200]}"), file=sys.stderr)
        sys.exit(1)
    except (urllib.error.URLError, socket.timeout) as e:
        print(red(f"✗ local request failed: {e}"), file=sys.stderr)
        sys.exit(1)

    full: list[str] = []
    ttft_ms: int | None = None
    with resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            delta = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
            if delta:
                if ttft_ms is None:
                    ttft_ms = int((time.monotonic() - start) * 1000)
                if as_json:
                    full.append(delta)
                else:
                    print(paper(delta), end="", flush=True)
                    full.append(delta)

    answer = "".join(full)
    total_ms = int((time.monotonic() - start) * 1000)
    # Overwrite the stash rather than leave the previous network exchange
    # sitting there. `last-exchange.json` has to describe the *last* ask or it
    # is a trap: `common ask --local "..."` followed by `common report` would
    # otherwise offer to send a question from ten minutes ago that has nothing
    # to do with what the user is looking at. The tombstone is what lets
    # `common report` refuse with the real reason instead of guessing.
    answer_text, answer_truncated = _truncate_bytes(answer, ANSWER_MAX_BYTES)
    _write_exchange_stash({
        "local": True,
        "gateway": None,
        "question": question,
        "answer": answer_text,
        "answer_truncated": answer_truncated,
        "request": {"region": None, "node": None, "model": chosen,
                    "compose": None},
        "timings": {"routing_ms": None, "ttft_ms": ttft_ms, "total_ms": total_ms},
        "routing": None,
    })
    if as_json:
        print(json.dumps({
            "answer": answer, "node": "local", "model": chosen,
            # No routing_ms: nothing was routed. The whole wait here is the
            # backend loading the model and generating, and ttft_ms is where it
            # shows.
            "routing_ms": None, "ttft_ms": ttft_ms, "total_ms": total_ms,
            "latency_ms": total_ms,
        }))
    else:
        print()
        print()
        print(dim("─" * 63))
        print(dim(f"served by   local ({chosen})   ·   never left this machine"))
        parts = []
        if ttft_ms is not None:
            parts.append(f"first token {_fmt_ms(ttft_ms)}")
        parts.append(f"total {_fmt_ms(total_ms)}")
        print(dim("   ·   ".join(parts)))
        if ttft_ms is not None and ttft_ms > 5000:
            print(comment(f"   {_fmt_ms(ttft_ms)} of that was {chosen} loading "
                          f"its model — the next one is fast."))


def _cmd_recommend_gateway(gateway: str, as_json: bool, machines: int, ram_gb: float) -> None:
    """What specialist does the network need next?

    Two modes. Without `--machines`, it reports the network's current gaps and
    what would fill them — for one person deciding what to contribute. With
    `--machines N`, it plans a whole set at once, which is the computer-lab
    case: twenty machines all installing the best model they can fit would
    produce twenty copies of one generalist, and a network of clones cannot
    beat its own best node however large it grows.
    """
    if machines > 1:
        try:
            plan = http_json("GET", f"{gateway}/demand/plan?machines={machines}&ram_gb={ram_gb}", timeout=30)
        except (urllib.error.URLError, socket.timeout) as e:
            print(red("✗ can't reach the network."), file=sys.stderr)
            print(comment(f"{e}"), file=sys.stderr)
            sys.exit(1)
        if as_json:
            print(json.dumps(plan))
            return

        print_banner_box(f"install plan for {machines} machines at {ram_gb:g}GB each")
        print()
        for entry in plan["plan"]:
            if not entry.get("catalogue_id"):
                print(f"  {entry['machine']:>3}.  " + red("nothing fits this machine"))
                print(dim(f"        {entry['reason']}"))
                continue
            role = entry["role"]
            badge = paper(" aggregator ", bold=True) if role == "aggregator" else blue(f" {role} ")
            print(f"  {entry['machine']:>3}.  {blue(entry['display_name'], bold=True)}  {badge}")
            print(dim(f"        common join --model {entry['catalogue_id']}"))
            print(comment(f"        {entry['reason']}"))
            print()
        lanes = plan["distinct_specialist_lanes"]
        print(dim("─" * 63))
        if plan["can_compose"]:
            print(paper(f"✓ {lanes} distinct specialist lanes + an aggregator — this network can compose."))
        else:
            print(red(f"✗ only {lanes} specialist lane(s) — not enough to compose."))
            print(comment("a panel needs at least two specialists who are each best at something."))
        print(comment(plan["note"]))
        return

    try:
        gaps = http_json("GET", f"{gateway}/demand/gaps", timeout=30)
    except (urllib.error.URLError, socket.timeout) as e:
        print(red("✗ can't reach the network."), file=sys.stderr)
        print(comment(f"{e}"), file=sys.stderr)
        sys.exit(1)

    if as_json:
        print(json.dumps(gaps))
        return

    print_banner_box("what the network is short of")
    print()
    if gaps["cold_start"]:
        print(comment("no requests logged yet — these are coverage gaps, not measured demand."))
        print()

    shown = 0
    for gap in gaps["domain_gaps"]:
        rec = gap.get("recommended")
        if not rec:
            continue
        shown += 1
        if shown > 6:
            break
        print(f"  {blue(gap['domain'], bold=True)}")
        print(dim(f"     {gap['demand']} recent request(s)  ·  {gap['coverage']} node(s) serving it"))
        verified = paper("  ✓ verified in lane") if rec["verified_in_lane"] else ""
        print(f"     → {rec['display_name']}{verified}")
        print(dim(f"       common join --model {rec['catalogue_id']}   ({rec['min_ram_gb']}GB+)"))
        print()

    if not shown:
        print(comment("no gaps — every declared domain has a node serving it."))
        print()

    clusters = gaps.get("unserved_clusters") or []
    if clusters:
        print(dim("─" * 63))
        print(red(f"{len(clusters)} cluster(s) of demand nothing in the catalogue covers:"))
        for c in clusters[:3]:
            print(dim(f"   · {c['requests']} requests — {c['verdict']}"))
        print(comment("this is a demand vector cloud: people are asking for something"))
        print(comment("the network has no specialist for. adding one to the catalogue"))
        print(comment("is a pull request, not a code change."))
    elif gaps["unserved_requests"]:
        print(dim(f"{gaps['unserved_requests']} request(s) matched no domain, but none clustered "
                  f"— scattered one-offs rather than a missing specialist."))


def _parse_ts(value: str | None) -> datetime | None:
    """An ISO timestamp from the gateway, as an aware datetime. None if absent
    or unparseable -- a malformed date is missing information, not a crash."""
    if not value:
        return None
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def _ago(ts: datetime | None) -> str:
    """Coarse elapsed time. Deliberately one unit: nobody reading a peer list
    needs "3 days, 4 hours" to decide a machine is gone."""
    if ts is None:
        return "never"
    secs = max(0, int((datetime.now(timezone.utc) - ts).total_seconds()))
    if secs < 90:
        return f"{secs}s"
    if secs < 90 * 60:
        return f"{secs // 60}m"
    if secs < 48 * 3600:
        return f"{secs // 3600}h"
    return f"{secs // 86400}d"


def _peer_state(node: dict) -> tuple[str, datetime | None]:
    """`live` | `down` | `gone`, and when the gateway last saw this node answer.

    The distinction rests on `last_seen_healthy`, which a health check stamps
    only when it *passed*. That is a different question from `last_heartbeat`,
    which records when the gateway last asked and ticks every pass whether the
    node replies or not -- so by that field every row ever registered looks
    equally fresh forever, which is exactly why the peer list never forgot
    anyone.

    A gateway older than that column omits the field. There is then genuinely
    no way to tell a two-minute reboot from a machine that left in July, so an
    unhealthy node is classed `gone` and collapsed rather than given a date we
    would be inventing.
    """
    if node.get("healthy"):
        return "live", _parse_ts(node.get("last_seen_healthy") or node.get("last_heartbeat"))
    seen = _parse_ts(node.get("last_seen_healthy"))
    if seen is None:
        return "gone", None
    age = (datetime.now(timezone.utc) - seen).total_seconds()
    return ("down" if age <= PEER_GRACE_SECONDS else "gone"), seen


def _cmd_peers_gateway(gateway: str, as_json: bool, show_all: bool = False) -> None:
    nodes = http_json("GET", f"{gateway}/nodes")
    classified = [(n, *_peer_state(n)) for n in nodes]
    live = [c for c in classified if c[1] == "live"]
    down = [c for c in classified if c[1] == "down"]
    gone = [c for c in classified if c[1] == "gone"]

    if as_json:
        # Same shape as before -- a list of node objects -- filtered by the
        # same rule the display uses, so `--json` and the screen never
        # disagree about who is on the network.
        print(json.dumps(nodes if show_all else [n for n, _, _ in live + down]))
        return

    if not nodes:
        print(dim("no peers reachable yet."))
        print(dim("  → common join"))
        return

    shown = live + down + (gone if show_all else [])
    if not shown:
        print(dim(f"nothing answering right now   ·   {len(gone)} machine(s) have left\n"))
        print(comment("the network is only the machines people lend it."))
        print(dim("  → common join"))
        return

    header = f"{len(shown)} peer(s)   ·   {len(live)} answering"
    if down:
        header += f"   ·   {len(down)} down"
    if gone and show_all:
        header += f"   ·   {len(gone)} gone"
    print(dim(header + "\n"))

    for n, state, seen in shown:
        if state == "live":
            badge, name, suffix = GLYPH_DONE, paper(n["name"]), ""
        elif state == "down":
            badge, name = GLYPH_FORMING, dim(n["name"])
            suffix = f"   ·   down {_ago(seen)}"
        else:
            badge, name = GLYPH_FAILED, dim(n["name"])
            suffix = f"   ·   left {_ago(seen)} ago" if seen else "   ·   never answered"
        tags = ", ".join(n.get("domain_tags") or []) or "untagged"
        print(f"{badge}  {name}")
        print(dim(f"   {n['model_name']}   ·   {tags}   ·   {n['avg_latency_ms']}ms avg{suffix}"))

    if gone and not show_all:
        print()
        print(comment(f"{len(gone)} machine(s) hidden — gone over a day, or never answered."))
        print(dim("  → common peers --all"))


def _cmd_demand_gateway(gateway: str, as_json: bool) -> None:
    nodes = http_json("GET", f"{gateway}/nodes")
    decisions = http_json("GET", f"{gateway}/decisions/recent?limit=200")

    demand: dict[str, int] = {}
    for d in decisions:
        if d.get("matched_domain"):
            demand[d["matched_domain"]] = demand.get(d["matched_domain"], 0) + 1
    coverage: dict[str, int] = {}
    for n in nodes:
        if n["healthy"] and n.get("domain_tags"):
            for t in n["domain_tags"]:
                coverage[t] = coverage.get(t, 0) + 1

    domains = sorted(set(demand) | set(coverage))
    if as_json:
        print(json.dumps({d: {"demand": demand.get(d, 0), "coverage": coverage.get(d, 0)} for d in domains}))
        return

    if not domains:
        print(dim("no domain-matched requests yet. the network hasn't seen enough traffic to show gaps."))
        return

    print(dim("domain coverage   ·   live\n"))
    max_val = max([1] + list(demand.values()) + list(coverage.values()))
    for d in domains:
        dv, cv = demand.get(d, 0), coverage.get(d, 0)
        bar_len = 20
        filled = int((dv / max_val) * bar_len) if max_val else 0
        bar = "█" * filled + "░" * (bar_len - filled)
        status = f"{GLYPH_DONE} ok" if cv > 0 else f"{GLYPH_FORMING} forming"
        print(f"  {d:28s} {paper(bar)}   {status}")
        print(dim(f"    {dv} request(s)   ·   {cv} node(s) serving it\n"))

    forming = [d for d in domains if coverage.get(d, 0) == 0 and demand.get(d, 0) > 0]
    if forming:
        print(f"a cloud is forming in {red(forming[0])}.")
        print(comment("no node serves it well yet. join a machine into this gap:"))
        print(dim(f"  → common join --auto"))


def _cmd_status_gateway(gateway: str, as_json: bool) -> None:
    identity = read_identity()
    if not identity:
        if as_json:
            print(json.dumps({"joined": False}))
            return
        print(dim("not currently on the commons."))
        print(dim("  → common join"))
        return

    try:
        nodes = http_json("GET", f"{gateway}/nodes")
    except (urllib.error.URLError, socket.timeout):
        nodes = []
    node = next((n for n in nodes if n["id"] == identity.get("node_id")), None)

    if as_json:
        print(json.dumps({"joined": True, "identity": identity, "node": node}))
        return

    since = time.time() - identity.get("joined_at", time.time())
    days = since / 86400
    print(f"node  {paper(identity['name'], bold=True)}   ·   on the commons {days:.1f} days\n")
    if node:
        badge = f"{GLYPH_DONE} healthy" if node["healthy"] else f"{GLYPH_FAILED} unhealthy"
        print(dim(f"status          {badge}"))
        print(dim(f"model           {node['model_name']}"))
        print(dim(f"avg latency     {node['avg_latency_ms']}ms"))
        print(dim(f"domain tags     {', '.join(node.get('domain_tags') or []) or 'untagged'}"))
    else:
        print(red("this node is no longer registered (deregistered or replaced)."))


def cmd_privacy(as_json: bool) -> None:
    """What the network keeps. Said once, on request, instead of after
    every answer -- a notice repeated forever stops being read."""
    facts = {
        "request_text": "not stored, unless you report that answer (common report)",
        "request_embedding": "stored, for demand analytics (which domains are underserved)",
        "recorded_per_request": ["which node answered", "score", "latency", "success"],
        "reported_answer": "the question, the answer and the routing you chose to attach, kept for 90 days",
        "visible_publicly": ["node names", "operators", "endpoint URLs", "models"],
        "node_operators_see": "the text of requests routed to their machine",
        "licence": "AGPL-3.0",
    }
    if as_json:
        print(json.dumps(facts, indent=2))
        return
    print()
    print(paper("What Common keeps", bold=True))
    print()
    print("  " + dim("your question") + "        not stored")
    print("  " + dim("its embedding") + "        stored — a vector, used to find")
    print("  " + " " * 21 + "domains the network is short of")
    print("  " + dim("per request") + "          which node answered, score,")
    print("  " + " " * 21 + "latency, whether it worked")
    print("  " + dim("a reported answer") + "    the question, the answer and the routing")
    print("  " + " " * 21 + "you chose to attach — see " + paper("common report"))
    print()
    print(dim("  The registry is public by design: node names, operators,"))
    print(dim("  endpoint URLs and models are visible to anyone. That is the"))
    print(dim("  point — you can see which machine answered you."))
    print()
    print(paper("What this does not protect you from", bold=True))
    print()
    print(dim("  Your question is sent to someone else's computer, and its"))
    print(dim("  operator can read it. Donated machines are run by strangers."))
    print(dim("  Treat the network like a public place: don't send anything"))
    print(dim("  you wouldn't want a stranger to read."))
    print()
    print(dim("  Reporting an answer shows it to a second reader: whoever"))
    print(dim("  runs the gateway. That is the point of a report — somebody"))
    print(dim("  has to be able to look at why the answer was bad — but it is"))
    print(dim("  a second reader, so " + paper("common report") + " always shows you the"))
    print(dim("  exact question and answer first and asks before sending."))
    print()
    print(dim("  Full detail: SECURITY.md in the repository."))
    print()


def cmd_whoami(as_json: bool) -> None:
    identity = read_identity()
    if not identity:
        if as_json:
            print(json.dumps(None))
            return
        print(dim("no identity yet. join the network first:"))
        print(dim("  → common join"))
        return
    if as_json:
        print(json.dumps(identity))
        return
    print(f"node      {paper(identity['name'], bold=True)}")
    print(dim(f"gateway   {identity['gateway']}"))
    print(dim(f"node id   {identity['node_id']}"))
    print()
    print(comment("this is a name-based identity, not a cryptographic keypair yet."))
    print(comment("no account, nothing to log into. Identity is this machine's local node file."))


def _cmd_contrib_gateway(gateway: str, as_json: bool) -> None:
    identity = read_identity()
    if not identity:
        print(dim("not currently on the commons."))
        print(dim("  → common join"))
        return
    decisions = http_json("GET", f"{gateway}/decisions/recent?limit=500")
    served = [d for d in decisions if d.get("chosen_node") == identity.get("node_id")]
    ok = sum(1 for d in served if d.get("ok"))

    if as_json:
        print(json.dumps({"requests_served": len(served), "ok": ok}))
        return

    since = time.time() - identity.get("joined_at", time.time())
    days = max(since / 86400, 0.01)
    print(f"node  {paper(identity['name'], bold=True)}   ·   on the commons {days:.1f} days\n")
    print(dim(f"requests served (last 500 logged)   {len(served)}"))
    print(dim(f"successful                          {ok}/{len(served)}" if served else dim("successful                          —")))
    print()
    print(comment(f"{len(served)} questions got answered because you left your gate open."))


def cmd_config(as_json: bool, args: argparse.Namespace) -> None:
    cfg = {
        "gateway": args.gateway,
        "region": args.region or None,
        "no_color": bool(os.environ.get("NO_COLOR")),
    }
    if as_json:
        print(json.dumps(cfg))
        return
    print(dim("gateway   ") + paper(cfg["gateway"]))
    print(dim("region    ") + paper(str(cfg["region"] or "(none set)")))
    print()
    print(dim("what the network retains, in words:"))
    print(comment("every request's embedding + which node answered + latency, for"))
    print(comment("demand analytics (see `common demand`). no raw question text,"))
    print(comment("no account, no telemetry beyond that. nothing sent home beyond"))
    print(comment("what's needed to route your request and log that decision —"))
    print(comment("with one exception you control: `common report` sends the"))
    print(comment("question and answer of an answer you call bad, and only after"))
    print(comment("showing you exactly what would go."))


def _cmd_leave_legacy(gateway: str) -> None:
    identity = read_identity()
    join_py = INSTALL_DIR / "join.py"
    if join_py.exists():
        import subprocess
        print(dim("checking for a running background node service..."))
        result = subprocess.run([sys.executable, str(join_py), "--no-update", "--remove-permanent"], capture_output=True, text=True)
        if result.returncode == 0 and "Removed" in result.stdout:
            print(f"{GLYPH_DONE} done. you're off the network.")
            print(comment("nothing was kept. your keypair stays on your machine."))
            return
    if identity:
        print(dim("no background service found, and no foreground session this command can reach."))
        print(comment(f"if `common join` is running in another terminal, press Ctrl+C there to leave."))
    else:
        print(dim("not currently on the commons."))


def _write_bytes_safely(path: Path, data: bytes) -> None:
    """Write beside the file, then swap it in, so a full disk never leaves a truncated copy behind."""
    tmp = path.with_name(path.name + ".new")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def cmd_join_or_serve(verb: str, gateway: str, args: argparse.Namespace, extra_model: str | None = None) -> None:
    utility_flags = {"--check", "--controls", "--remove-permanent", "--help", "-h", "--list-catalogue"}
    if not utility_flags.intersection(args.rest or []) and not _waitlist_join_ready(getattr(args, "json", False), defer_launch=True):
        raise SystemExit(2)
    join_py = INSTALL_DIR / "join.py"
    checkout_join = Path(__file__).resolve().parent.parent / "join" / "join.py"
    if (Path(__file__).resolve().parent.parent / ".git").exists() and checkout_join.is_file():
        # A checkout runs its own join.py, which matches this CLI. Nothing is fetched.
        join_py = checkout_join
    elif args.no_update:
        # The join script ships next to this file in every installed copy. With
        # --no-update (which the desktop always passes) it is used as installed and
        # nothing is fetched; a first run installs the bundled copy instead.
        # join.py imports worker and runtime from its own directory, so a first run
        # installs all three from the bundle, not just join.py.
        bundle = Path(__file__).resolve().parent
        for name in ("join.py", "worker.py", "runtime.py"):
            target = INSTALL_DIR / name
            if target.exists():
                continue
            if not (bundle / name).exists():
                print(red(f"✗ {name} is not installed and is not bundled with this CLI"), file=sys.stderr)
                sys.exit(1)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((bundle / name).read_bytes())
    elif not _LAUNCHER_CURRENT:
        try:
            _install_update_bundle(_fetch_update_bundle())
        except (OSError, ValueError) as error:
            if not join_py.exists():
                print(red(f"✗ couldn't install the join launcher: {error}"), file=sys.stderr)
                sys.exit(1)
            print(dim(f"warning: couldn't refresh the join launcher ({error}); using the installed copy."), file=sys.stderr)

    if verb == "serve":
        print(dim(f"putting {extra_model} out to graze on the commons.\n"))

    argv = [sys.executable, str(join_py)]
    argv += ["--gateway", gateway]
    if args.no_update or _LAUNCHER_CURRENT or join_py == checkout_join:
        argv += ["--no-update"]
    if extra_model:
        argv += ["--model", extra_model, "--auto"]
    elif args.auto:
        argv += ["--auto"]
    if args.model and not extra_model:
        argv += ["--model", args.model]
    if args.region:
        argv += ["--region", args.region]
    # Only the user-facing CLI chooses the background default. Older installed services and
    # desktop launchers invoke join.py directly, so an update must not make them reinstall themselves.
    rest = args.rest or []
    action_flags = {"--foreground", "--permanent", "--check", "--controls", "--remove-permanent", "--help", "-h",
                    "--legacy", "--lan", "--list-catalogue"}
    if verb == "join" and not action_flags.intersection(rest):
        argv += ["--permanent"]
    if (verb == "join" and "--permanent" in argv + rest and join_py != checkout_join
            and not args.no_update and "--no-update" not in rest):
        argv += ["--background-updates"]
    # Forward remaining flags intact, including presets and resource choices.
    argv += rest

    _exec(argv)


# --- Test --------------------------------------------------------------------
# `common test` is a *network* measurement, not a quality benchmark -- bench/
# owns scoring against real datasets (GSM8K/HumanEval/MMLU). This answers the
# three questions you need answered while standing in a room with several
# machines: is every node actually reachable, how fast is each one, and does
# routing land each domain on a node that claims that domain.
#
# Stdlib only, like the rest of this file, so it runs anywhere `common` does.
# Every machine can run it independently -- results carry the client identity,
# so merging the JSONL from each PC gives you each one's view of the network.

TEST_DIR = INSTALL_DIR / "tests"

# Short, deterministic, single-token-ish answers. `expect` is a smoke check
# (substring, case-insensitive), NOT a benchmark score -- a probe marked
# incorrect here means "look at this node", not "this model scores X".
PROBES = [
    {"id": "math-1",    "domain": "math",    "expect": "391",
     "prompt": "What is 17 * 23? Reply with only the number."},
    {"id": "math-2",    "domain": "math",    "expect": "5",
     "prompt": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Reply with only the number."},
    {"id": "code-1",    "domain": "code",    "expect": "def is_even",
     "prompt": "Write a Python function is_even(n) that returns True when n is even. Reply with only code."},
    {"id": "code-2",    "domain": "code",    "expect": "3",
     "prompt": "In Python, what does len([1, 2, 3]) return? Reply with only the number."},
    {"id": "general-1", "domain": "general", "expect": "canberra",
     "prompt": "What is the capital of Australia? Reply with only the city name."},
    {"id": "general-2", "domain": "general", "expect": "orwell",
     "prompt": "Who wrote the novel 1984? Reply with only the author's surname."},
    {"id": "reason-1",  "domain": "general", "expect": "1",
     "prompt": "Sally has 3 brothers. Each brother has 2 sisters. How many sisters does Sally have? Reply with only the number."},
    {"id": "legal-1",   "domain": "legal",   "expect": None,
     "prompt": "In one sentence, what is the difference between civil law and criminal law?"},
]


def _pct(values: list[int], p: int) -> int | None:
    """Linear-interpolated percentile. Report p50/p90, never means -- latency
    distributions here are long-tailed and a mean hides exactly the cold-start
    behaviour we care about."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return int(round(s[lo] + (s[hi] - s[lo]) * (k - lo)))


def _fmt_ms(ms: int | None) -> str:
    if ms is None:
        return "—"
    return f"{ms}ms" if ms < 1000 else f"{ms / 1000:.1f}s"


def _output_rate(text: str, total_ms: int, ttft_ms: int | None) -> tuple[int, float | None]:
    """Estimate generated tokens and decode rate without assuming a model tokenizer.

    Four UTF-8 bytes per token is a rough cross-language estimate, not an exact
    token count. The rate excludes time-to-first-token when available.
    """
    output_tokens = round(len(text.encode("utf-8")) / 4)
    decode_ms = max(total_ms - (ttft_ms or 0), 0)
    tok_s = round(output_tokens * 1000 / decode_ms, 1) if decode_ms > 0 else None
    return output_tokens, tok_s


def _link_probe(endpoint_url: str, attempts: int = 3, timeout: float = 15.0) -> int | None:
    """Round-trip to a node's own public endpoint, doing no inference.

    This is the measurement that separates "this machine's model is slow" from
    "the link to this machine is slow" -- GET /models loads nothing and
    generates nothing, so what's left is tunnel + that operator's uplink.
    Min of N, because we want the floor of the link, not its worst sample.

    Caveat worth keeping in mind when reading the numbers: this is measured
    client->node, whereas real traffic goes gateway->node. It is a proxy for
    that leg, not the same path.
    """
    url = endpoint_url.rstrip("/") + "/models"
    best: int | None = None
    for _ in range(attempts):
        t = time.monotonic()
        try:
            with urllib.request.urlopen(url, timeout=timeout):
                pass
        except urllib.error.HTTPError:
            pass  # any HTTP answer still proves the round trip -- time it
        except (urllib.error.URLError, socket.timeout, OSError):
            continue
        ms = int((time.monotonic() - t) * 1000)
        best = ms if best is None else min(best, ms)
    return best


def _probe_once(gateway: str, prompt: str, node: str | None = None, timeout: float = 180.0,
                direct_url: str | None = None, direct_model: str | None = None) -> dict:
    """One streamed request. Always returns a measurement dict, never raises.

    Streams deliberately: with stream=False the only timing you get is total
    duration, which mostly measures how long the answer was. Time-to-first-token
    is the number that actually reflects routing + network + model load.

    `direct_url` bypasses the gateway and talks to the node's endpoint straight
    -- same prompt, same node, one hop fewer. The difference between the two
    is what the gateway costs (embed + score + proxy).
    """
    if direct_url:
        url = direct_url.rstrip("/") + "/chat/completions"
        model = direct_model or "auto"
    else:
        url = f"{gateway}/v1/chat/completions"
        model = "auto"

    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True}
    headers = {"Content-Type": "application/json"}
    if node and not direct_url:
        # Forcing a node also disables the gateway's fallback (see gateway.py),
        # which is what we want -- a failure here must surface as that node's
        # failure, not get silently masked by the runner-up.
        headers["X-Common-Node"] = node
    if not direct_url:
        # Gateway requests carry this machine's contributor token (never sent
        # straight to a node -- see contributor_headers) and the client string.
        headers.update(gateway_headers(contributor_headers(gateway)))

    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    start = time.monotonic()
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"http {e.code}: {e.read().decode(errors='ignore')[:200]}",
                "total_ms": int((time.monotonic() - start) * 1000)}
    except (urllib.error.URLError, socket.timeout) as e:
        return {"ok": False, "error": f"unreachable: {e}",
                "total_ms": int((time.monotonic() - start) * 1000)}

    served_by = resp.headers.get("X-Common-Node")
    score = resp.headers.get("X-Common-Score")
    ttft_ms: int | None = None
    chunks = 0
    text: list[str] = []
    gaps: list[int] = []   # inter-token arrival gaps -- the jitter signature
    last_tok: float | None = None

    try:
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                delta = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
                if delta:
                    now = time.monotonic()
                    if ttft_ms is None:
                        ttft_ms = int((now - start) * 1000)
                    else:
                        # A steady p50 with a fat p90/max means the link is
                        # stalling, not the model -- a model generates at a
                        # roughly constant rate, a congested uplink does not.
                        gaps.append(int((now - last_tok) * 1000))
                    last_tok = now
                    chunks += 1
                    text.append(delta)
    except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as e:
        return {"ok": False, "served_by": served_by, "error": f"stream broke: {e}",
                "total_ms": int((time.monotonic() - start) * 1000), "ttft_ms": ttft_ms}

    total_ms = int((time.monotonic() - start) * 1000)
    answer = "".join(text)
    gen_ms = (total_ms - ttft_ms) if ttft_ms is not None else 0
    return {
        "ok": bool(answer),
        "served_by": served_by,
        "score": score,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        # One SSE content delta is ~1 token for an OpenAI-compatible server,
        # but it is an approximation -- the gateway does not yet forward usage
        # counts (TODO: add tokens_in/tokens_out to decisions).
        "out_tokens_approx": chunks,
        "tok_s_approx": round(chunks / (gen_ms / 1000.0), 2) if gen_ms > 0 else None,
        "gap_p50_ms": _pct(gaps, 50),
        "gap_p90_ms": _pct(gaps, 90),
        "gap_max_ms": max(gaps) if gaps else None,
        "answer": answer,
        "error": None if answer else "empty response",
    }


def _probe_correct(expect: str | None, answer: str) -> bool | None:
    if not expect:
        return None  # unscored probe (open-ended) -- still measured for latency
    return expect.lower() in (answer or "").lower()


def cmd_test(gateway: str, args: argparse.Namespace) -> None:
    repeats = 3 if args.full else max(1, args.repeats)
    started = time.time()
    host = socket.gethostname()
    run_id = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(started))}-{host}"

    admin_token = getattr(args, "admin_token", None)
    has_endpoint_urls = False

    try:
        if admin_token:
            headers = {"X-Common-Admin-Token": admin_token}
            nodes = http_json("GET", f"{gateway}/admin/nodes", headers=headers)
            has_endpoint_urls = True
        else:
            nodes = http_json("GET", f"{gateway}/nodes")
            has_endpoint_urls = bool(nodes and nodes[0].get("endpoint_url"))
    except urllib.error.HTTPError as e:
        if e.code == 401 and admin_token:
            print(red("✗ admin token rejected."), file=sys.stderr)
            print(comment("check COMMON_ADMIN_TOKEN or --admin-token value."), file=sys.stderr)
            sys.exit(1)
        if e.code == 404 and admin_token:
            print(red("✗ /admin/nodes not found — gateway may need updating."), file=sys.stderr)
            sys.exit(1)
        print(red("✗ can't reach the network."), file=sys.stderr)
        print(comment(f"{e}"), file=sys.stderr)
        sys.exit(1)
    except (urllib.error.URLError, socket.timeout) as e:
        print(red("✗ can't reach the network."), file=sys.stderr)
        print(comment(f"{e}"), file=sys.stderr)
        sys.exit(1)

    healthy = [n for n in nodes if n["healthy"]]
    if not healthy:
        print(red("✗ no healthy nodes to test."), file=sys.stderr)
        print(dim("  → put this machine on the commons:   common join"), file=sys.stderr)
        sys.exit(1)

    tags_by_name = {n["name"]: (n.get("domain_tags") or []) for n in nodes}

    # Gateway round-trip, measured before any inference. Everything else in
    # this run sits on top of this number, so it has to be recorded separately
    # or you cannot tell gateway overhead from node slowness.
    print(f"{GLYPH_WORK} {dim('measuring gateway round-trip')}")
    rtts = []
    for _ in range(5):
        t = time.monotonic()
        try:
            http_json("GET", f"{gateway}/health", timeout=10)
            rtts.append(int((time.monotonic() - t) * 1000))
        except (urllib.error.URLError, socket.timeout):
            pass
    rtt = min(rtts) if rtts else None
    print(dim(f"  gateway rtt   {_fmt_ms(rtt)}   ·   {len(healthy)} healthy node(s)   ·   "
              f"{len(PROBES)} probe(s) × {repeats} repeat(s)"))
    print()

    # Per-node link measurement, before any inference. Two numbers per node:
    #   link_rtt_ms    -- reach the node, load nothing, generate nothing.
    #                     Pure tunnel + that operator's uplink.
    #   direct_ttft_ms -- same node, same trivial prompt, gateway bypassed.
    # Together with the gateway-routed TTFT these separate the three things
    # that a single latency number otherwise smears into one: the network to
    # that device, the model on that device, and the gateway in between.
    #
    # Requires endpoint_url, which is now admin-only. Without an admin token,
    # direct link probing is skipped.
    links: dict[str, dict] = {}
    if not args.routing_only:
        if not has_endpoint_urls:
            print(dim("skipping direct link probing — endpoint URLs are admin-only."))
            print(comment("to measure link latency directly, pass --admin-token or set $COMMON_ADMIN_TOKEN."))
            print()
        else:
            print(f"{GLYPH_WORK} {dim('measuring the link to each node (no inference)')}")
            for n in healthy:
                link_rtt = _link_probe(n["endpoint_url"])
                direct = _probe_once(gateway, "Reply with exactly: OK", timeout=120,
                                     direct_url=n["endpoint_url"], direct_model=n["model_name"])
                links[n["name"]] = {
                    "link_rtt_ms": link_rtt,
                    "direct_ttft_ms": direct.get("ttft_ms") if direct.get("ok") else None,
                    "direct_ok": bool(direct.get("ok")),
                    "direct_error": direct.get("error"),
                }
                note = "" if direct.get("ok") else red("  (direct probe failed)")
                print(dim(f"   {n['name']:<30} link {_fmt_ms(link_rtt):>7}   "
                          f"direct ttft {_fmt_ms(direct.get('ttft_ms')):>7}") + note)
            print()

    out_path = Path(args.out) if args.out else TEST_DIR / f"{run_id}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fh = out_path.open("w")

    def emit(rec: dict) -> None:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()  # flush per record so a Ctrl+C mid-run still leaves usable data

    emit({
        "type": "manifest", "run_id": run_id, "started_at": started, "gateway": gateway,
        "gateway_rtt_ms": rtt, "repeats": repeats, "links": links,
        "client": {"host": host, "os": platform.system(), "release": platform.release(),
                   "machine": platform.machine(), "python": platform.python_version()},
        "nodes": [{"name": n["name"], "model": n["model_name"], "operator": n.get("operator"),
                   "region": n.get("region"), "domain_tags": n.get("domain_tags"),
                   "healthy": n["healthy"], "avg_latency_ms": n.get("avg_latency_ms")} for n in nodes],
    })

    # Build the full work list up front, then shuffle it. Running all of node A
    # then all of node B confounds the comparison with time-of-day: home uplinks
    # are not the same at 4pm as at 9pm. Interleaving costs nothing and removes it.
    work: list[tuple[str, str | None, dict, int]] = []
    if not args.routing_only:
        for node in healthy:
            for probe in PROBES:
                for r in range(repeats):
                    work.append(("node", node["name"], probe, r))
    if not args.nodes_only:
        for probe in PROBES:
            for r in range(repeats):
                work.append(("routing", None, probe, r))
    random.Random(1234).shuffle(work)  # fixed seed: same interleaving on every machine

    results: list[dict] = []
    tty = sys.stdout.isatty()
    for i, (phase, node_name, probe, rep) in enumerate(work, 1):
        if tty:
            label = node_name or "auto-route"
            status = f"{i}/{len(work)}  {label}  {probe['id']}"
            print("\r" + GLYPH_WORK + " " + dim(f"{status:<66}"), end="", flush=True)
        m = _probe_once(gateway, probe["prompt"], node=node_name)
        rec = {
            "type": "probe", "run_id": run_id, "phase": phase, "at": time.time(),
            "forced_node": node_name, "probe_id": probe["id"], "domain": probe["domain"],
            "repeat": rep, "correct": _probe_correct(probe["expect"], m.get("answer", "")),
            "routed_tags": tags_by_name.get(m.get("served_by") or "", []),
            **{k: v for k, v in m.items() if k != "answer"},
            "answer": (m.get("answer") or "")[:600],
        }
        results.append(rec)
        emit(rec)
    if tty:
        print("\r" + " " * 78 + "\r", end="")

    # --- Node sweep summary ---
    if not args.routing_only:
        print(f"{GLYPH_ROUTE} {paper('node sweep', bold=True)}")
        for node in healthy:
            rs = [r for r in results if r["phase"] == "node" and r["forced_node"] == node["name"]]
            if not rs:
                continue
            ok = [r for r in rs if r["ok"]]
            ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
            totals = [r["total_ms"] for r in ok if r.get("total_ms") is not None]
            toks = [r["tok_s_approx"] for r in ok if r.get("tok_s_approx")]
            scored = [r for r in rs if r["correct"] is not None]
            n_correct = sum(1 for r in scored if r["correct"])
            badge = GLYPH_DONE if len(ok) == len(rs) else (GLYPH_FORMING if ok else GLYPH_FAILED)
            print(f"{badge}  {paper(node['name'])}   {dim(node['model_name'])}")
            print(dim(f"   {len(ok)}/{len(rs)} ok   ·   ttft p50 {_fmt_ms(_pct(ttfts, 50))} / p90 {_fmt_ms(_pct(ttfts, 90))}"
                      f"   ·   total p50 {_fmt_ms(_pct(totals, 50))}"
                      f"   ·   ~{round(sum(toks) / len(toks), 1) if toks else '—'} tok/s"
                      f"   ·   {n_correct}/{len(scored)} correct"))

            # Split the observed TTFT into the three things it actually
            # contains, so a slow node can be blamed on the right layer.
            link = links.get(node["name"], {})
            link_rtt, direct_ttft = link.get("link_rtt_ms"), link.get("direct_ttft_ms")
            ttft_p50 = _pct(ttfts, 50)
            parts = [f"link {_fmt_ms(link_rtt)}"]
            if direct_ttft is not None and link_rtt is not None:
                parts.append(f"model ~{_fmt_ms(max(direct_ttft - link_rtt, 0))}")
            if direct_ttft is not None and ttft_p50 is not None:
                parts.append(f"gateway ~{_fmt_ms(max(ttft_p50 - direct_ttft, 0))}")
            print(dim(f"   where the time goes:   {'   ·   '.join(parts)}"))

            g50 = [r["gap_p50_ms"] for r in ok if r.get("gap_p50_ms") is not None]
            g90 = [r["gap_p90_ms"] for r in ok if r.get("gap_p90_ms") is not None]
            gmx = [r["gap_max_ms"] for r in ok if r.get("gap_max_ms") is not None]
            if g50:
                stall = max(gmx) if gmx else 0
                # max(..., 1) so a sub-millisecond p50 can't make every run
                # look like it stalled.
                jitter_note = red("   ← stalling, look at the link") if stall > 10 * max(_pct(g50, 50), 1) else ""
                print(dim(f"   token gaps:   p50 {_fmt_ms(_pct(g50, 50))}   ·   "
                          f"p90 {_fmt_ms(_pct(g90, 90))}   ·   max {_fmt_ms(stall)}") + jitter_note)

            for r in rs:
                if not r["ok"]:
                    print(comment(f"{r['probe_id']} failed: {r.get('error')}"))
        print()
        print(comment("link = client→node, no inference (a proxy for the gateway→node leg,"))
        print(comment("not the same path). model = direct-to-node ttft minus link."))
        print(comment("gateway = routed ttft minus direct ttft: embedding, scoring, proxying."))
        print()

    # --- Routing summary ---
    if not args.nodes_only:
        print(f"{GLYPH_ROUTE} {paper('routing', bold=True)}")
        routed = [r for r in results if r["phase"] == "routing"]
        by_domain: dict[str, list[dict]] = {}
        for r in routed:
            by_domain.setdefault(r["domain"], []).append(r)
        hits = misses = 0
        for domain in sorted(by_domain):
            rs = by_domain[domain]
            landed = [r for r in rs if domain in (r.get("routed_tags") or [])]
            hits += len(landed)
            misses += len(rs) - len(landed)
            mark = GLYPH_DONE if len(landed) == len(rs) else GLYPH_FORMING
            print(f"  {mark}  {domain:10s} {dim(f'{len(landed)}/{len(rs)} landed on a node tagged {domain}')}")
            for r in rs:
                if domain not in (r.get("routed_tags") or []):
                    where = r.get("served_by") or "nowhere"
                    print(comment(f"{r['probe_id']} → {where} ({', '.join(r.get('routed_tags') or []) or 'untagged'})"))
        total_routed = hits + misses
        if total_routed:
            pct = round(100 * hits / total_routed)
            print(dim(f"  routing accuracy   {hits}/{total_routed}  ({pct}%)"))
            print(comment("measured against node domain_tags, not answer quality -- "
                          "run bench/ for that"))
        print()

    ok_n = sum(1 for r in results if r["ok"])
    print(dim("─" * 63))
    print(dim(f"{len(results)} request(s)   ·   {ok_n} ok   ·   {len(results) - ok_n} failed"
              f"   ·   {int(time.time() - started)}s"))
    print(dim(f"results   {out_path}"))
    print(comment("run this on every machine, then merge the jsonl -- each one records"))
    print(comment("its own client-side view, which is where network asymmetry shows up"))

    if args.json:
        print(json.dumps({"run_id": run_id, "out": str(out_path), "gateway_rtt_ms": rtt,
                          "requests": len(results), "ok": ok_n}))

    fh.close()


def _parse_test_flags(args: argparse.Namespace) -> argparse.Namespace:
    """The top-level parser puts everything after the verb into `rest`
    (argparse.REMAINDER), so `common test --full` never reaches it -- the flag
    lands in rest and is silently ignored. Re-parse the leftovers here so the
    flags work in the position people actually type them."""
    p = argparse.ArgumentParser(prog="common test", add_help=False)
    p.add_argument("--gateway")
    p.add_argument("--repeats", type=int)
    p.add_argument("--full", action="store_true")
    p.add_argument("--nodes-only", action="store_true")
    p.add_argument("--routing-only", action="store_true")
    p.add_argument("--out")
    p.add_argument("--json", action="store_true")
    p.add_argument("--admin-token")
    sub, _ = p.parse_known_args(args.rest)
    for key, value in vars(sub).items():
        if value not in (None, False):  # only override what was actually passed
            setattr(args, key, value)
    return args


def cmd_help(verb: str | None) -> None:
    print(__doc__)


def _repl_args(line: str) -> list[str]:
    """Split a /command's arguments the way a shell would.

    `/report "it said Sydney" --reason wrong` has to reach `cmd_report` as three
    arguments, not five -- a bare `.split()` turns a quoted note into loose words
    and the note quietly becomes something the user did not type. shlex handles
    it, and its one failure mode (an unbalanced quote) is swallowed rather than
    fatal: an interactive session must not die on a stray apostrophe.
    """
    parts = line.split(maxsplit=1)
    rest = parts[1] if len(parts) > 1 else ""
    if not rest:
        return []
    try:
        return shlex.split(rest)
    except ValueError:
        return rest.split()


def build_repl_help() -> str:
    return dim(
        "/ask (implicit: just type)  /benchmark  /status  /peers  /privacy  /whoami  /report  /reports\n"
        "/update  /help  /exit     (join and leave belong in their own terminal: `common join`)"
    )


_BENCHMARK_PROMPTS = (
    "What is photosynthesis? Answer in one concise sentence.",
    "Why do metal objects feel colder than wooden objects in the same room? Answer in one concise sentence.",
    "Explain how a bicycle stays upright while moving, including the role of steering and balance. Answer in two sentences.",
    "A small town wants to reduce summer water use without restricting essential household needs. Suggest practical changes for gardens, public spaces, and leaky infrastructure, and explain which should come first. Answer in two sentences.",
    "A community library has a limited budget and wants to make its collection more useful to teenagers. Describe how it could learn what local teens need, choose materials and activities, involve teens in decisions, and tell whether the changes are helping. Answer in two sentences.",
    "A coastal city is planning for heavier rainfall over the next twenty years. Compare the benefits and drawbacks of restoring wetlands, enlarging drains, adding permeable pavement, and limiting construction in flood-prone areas. Recommend a balanced order for taking action. Answer in three sentences.",
    "A school is considering replacing some printed textbooks with shared tablets. Discuss accessibility, repair and replacement costs, student privacy, internet access, teacher workload, and the environmental effects of both options. Give a practical recommendation for a first-year trial and say what evidence should guide the decision to continue. Answer in three sentences.",
    "A neighborhood has several vacant lots, hot summer afternoons, and residents with different mobility needs. Propose a small public garden plan that accounts for shade, paths, seating, water use, maintenance, and ways for residents to choose what is planted. Explain how to start with a low-cost pilot and evaluate it. Answer in three sentences.",
    "How can a team make a useful meeting agenda? Answer in one concise sentence.",
    "A family is choosing between repairing an older appliance and buying a more efficient replacement. Explain what information about repair cost, expected lifespan, energy use, reliability, and disposal would help them make a fair comparison. Give a simple decision rule. Answer in two sentences.",
)


def cmd_benchmark(model: str | None, *, local: bool = False) -> None:
    """Run ten sequential greedy prompts through this node's measured layer API."""
    if _use_gateway() or local:
        print(red("✗ /benchmark measures the joined layer network, not legacy gateway or local-only mode."))
        return
    status, health = _read_layer_status()
    base = _layer_api_base(status)
    if health != "up":
        _say_no_local_peer(health, status)
        return
    try:
        api_health = _get_json(base + "/health", timeout=5)
    except (OSError, ValueError, AttributeError) as e:
        print(red("✗ can't reach this node's chat API."))
        print(comment(str(e)))
        return
    if not api_health.get("ready", True):
        print(red("✗ the local model is still loading; try /benchmark again when `common status` says up."))
        return

    print(f"{GLYPH_WORK} running 10 sequential greedy requests (max 96 output tokens each)")
    print(dim("Each request is recorded by the network API; the first may include cold-start delay."))
    print()
    completed = failed = 0
    drafted = accepted = 0
    for index, prompt in enumerate(_BENCHMARK_PROMPTS, 1):
        body = {"model": model or "auto", "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 96, "temperature": 0, "stream": True}
        request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        started = time.monotonic()
        ttft_ms = None
        done = False
        failure = None
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                for raw in response:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[len("data:"):].strip()
                    if payload == "[DONE]":
                        done = True
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        failure = str((chunk["error"] or {}).get("message") or chunk["error"])
                        break
                    delta = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
                    if delta and ttft_ms is None:
                        ttft_ms = int((time.monotonic() - started) * 1000)
            if not done and failure is None:
                failure = "stream ended before completion"
        except urllib.error.HTTPError as e:
            failure = f"HTTP {e.code}: {e.read().decode(errors='ignore')[:180]}"
        except (urllib.error.URLError, socket.timeout, OSError) as e:
            failure = f"request failed: {e}"

        word_count = len(prompt.split())
        if failure:
            failed += 1
            print(red(f"  {index:>2}/10  failed ({word_count} prompt words): {failure}"))
            continue

        completed += 1
        try:
            last = (_get_json(base + "/health", timeout=3).get("speculation") or {}).get("last_request") or {}
        except (OSError, ValueError, AttributeError):
            last = {}
        proposed, kept = last.get("proposed") or 0, last.get("accepted") or 0
        drafted += proposed
        accepted += kept
        spec = f"drafts {kept}/{proposed}" if proposed else f"no drafts ({last.get('reason') or 'not reported'})"
        elapsed_ms = int((time.monotonic() - started) * 1000)
        print(f"  {index:>2}/10  {word_count:>3} prompt words · TTFT {_fmt_ms(ttft_ms)} · total {_fmt_ms(elapsed_ms)} · {spec}")

    print()
    print(f"{GLYPH_DONE} benchmark finished: {completed} completed, {failed} failed")
    print(dim(f"local speculation: {accepted}/{drafted} accepted draft tokens" if drafted
              else "no draft tokens were reported during this run"))
    print(dim("Public API metrics refresh on the next node heartbeat, usually within 15 seconds."))


def interactive_session(gateway: str, args: argparse.Namespace) -> None:
    if not args.local and not _waitlist_ready(args.json):
        return
    print_banner_box("the commons. belonging to everyone and no one.")
    print()
    print(dim(f"  {RELEASE} · v{VERSION} Beta"))
    print(dim("you're in the interactive session. type a question, or a /command."))
    print(build_repl_help())
    print()
    session_model: str | None = args.model
    session_local = args.local
    while True:
        try:
            line = input(blue("› ", bold=True)).strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return
        if line == "/help":
            print(build_repl_help())
            continue
        if line == "/status":
            cmd_status(gateway, False)
            continue
        if line == "/benchmark":
            cmd_benchmark(session_model, local=session_local)
            continue
        if line == "/peers" or line.startswith("/peers "):
            rest = line.split()[1:]
            cmd_peers(gateway, False, show_all=bool(rest) and rest[0] in ("all", "--all"))
            continue
        if line == "/demand":
            cmd_demand(gateway, False)
            continue
        if line == "/recommend" or line.startswith("/recommend "):
            parts = line.split()
            # `/recommend 20` plans twenty machines -- the lab case, without
            # making anyone leave the session to type a flag.
            count = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
            cmd_recommend(gateway, False, count, args.ram if hasattr(args, "ram") else 8.0)
            continue
        if line == "/contrib":
            cmd_contrib(gateway, False)
            continue
        if line == "/privacy":
            cmd_privacy(False)
            continue
        if line == "/whoami":
            cmd_whoami(False)
            continue
        if line == "/config":
            cmd_config(False, args)
            continue
        if line == "/update" or line.startswith("/update "):
            cmd_update(force=any(t in ("--force", "--force-update") for t in line.split()[1:]))
            continue
        if line.startswith("/test"):
            # /test full -> the 3-repeat sweep, same as `common test --full`
            args.full = "full" in line.split()[1:]
            cmd_test(gateway, args)
            continue
        if line == "/reports" or line.startswith("/reports "):
            cmd_reports(gateway, False, _repl_args(line), args)
            continue
        if line == "/report" or line.startswith("/report "):
            # The whole point of the preview is that it is read before anything
            # is sent, so this goes through the same prompt as the command line
            # rather than straight to the gateway.
            cmd_report(gateway, False, _repl_args(line), args)
            continue
        if line == "/local":
            session_local = not session_local
            print(dim(f"local-only: {'on' if session_local else 'off'}"))
            continue
        if line.startswith("/model"):
            parts = line.split(maxsplit=1)
            session_model = parts[1] if len(parts) > 1 else None
            print(dim(f"model pinned to: {session_model or '(auto)'}"))
            continue
        if line in ("/join", "/serve", "/leave"):
            print(dim(f"run this from a real terminal instead: common {line[1:]}"))
            print(comment("join/leave manage a long-running process and a background"))
            print(comment("service -- not something to do mid-session here."))
            continue
        if line.startswith("/"):
            print(dim(f"unknown command: {line}"))
            continue
        cmd_ask(gateway, line, args.region, session_model, session_local, False, False, args.verbose, temperature=getattr(args, "temperature", None))
        print()


def main() -> None:
    _force_utf8_output()
    sys.stdout.reconfigure(line_buffering=True)
    _enable_windows_ansi()

    parser = argparse.ArgumentParser(prog="common", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False)
    parser.add_argument("verb", nargs="?", default=None)
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    parser.add_argument("--gateway", default=os.environ.get("COMMON_GATEWAY_URL", DEFAULT_GATEWAY))
    parser.add_argument("--region", default=None)
    parser.add_argument("--temperature", type=float, default=None, help="ask (layer network): sampling temperature. Default 0 (greedy, enables speculative decoding); above 0 samples normally")
    parser.add_argument("--model", default=None, help="join: a layer-network model to serve (qwen3-8b, bonsai-8b, bonsai-27b, bonsai-2-9b, bonsai-2-27b), same as --network NAME")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--legacy", action="store_true", help="Retired: talk to the old whole-model gateway (same as COMMON_LEGACY_GATEWAY=1). That gateway is gone; omit this flag")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("-q", "--quiet", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--no-update", action="store_true", default=bool(os.environ.get("COMMON_NO_UPDATE")))
    parser.add_argument("--force-update", action="store_true",
                        default=bool(os.environ.get("COMMON_FORCE_UPDATE")),
                        help="self-update even from a git checkout, discarding local changes")
    # Composition control. Default (unset) sends no header, and the gateway's
    # shipped default is `never` (Alpha: donation platform). --compose opts a
    # request in; --no-compose makes the default explicit — the control arm
    # for any comparison you want to run yourself.
    parser.add_argument("--no-compose", action="store_true", help="ask: force a single node, never a panel (the Alpha default)")
    parser.add_argument("--compose", action="store_true", help="ask: compose wherever structurally possible (off by default in Alpha)")
    # `common peers` only
    parser.add_argument("--all", action="store_true", help="peers: include machines that have left")
    # `common report` only. These are also picked out of `rest` when they are
    # written after the verb, which is how they read to type -- REMAINDER means
    # only one of the two positions can reach argparse, so both are handled.
    parser.add_argument("--reason", default=None, help="report: why the answer was bad (" + ", ".join(REPORT_REASONS) + ")")
    parser.add_argument("--category", default=None, help="report: what part of the product (" + ", ".join(REPORT_CATEGORIES) + ")")
    parser.add_argument("--contact", default=None, help="report: how to reach you about this (optional, ≤200 chars)")
    parser.add_argument("--rating", default=None, help="report: 1-5, how the *reporting* went")
    parser.add_argument("-y", "--yes", action="store_true", help="report: skip the confirmation prompt (nothing is previewed away)")
    parser.add_argument("--save-only", action="store_true", help="report: save on this machine, send later with `common reports --retry`")
    # `common reports` only
    parser.add_argument("--unsent", action="store_true", help="reports: only the ones not yet sent")
    parser.add_argument("--retry", action="store_true", help="reports: send every report still waiting")
    # `common recommend` only
    parser.add_argument("--machines", type=int, default=1, help="recommend: plan an install across N machines")
    parser.add_argument("--ram", type=float, default=8.0, help="recommend: RAM per machine in GB (default 8)")
    # `common test` only
    parser.add_argument("--repeats", type=int, default=1, help="test: repeats per probe per node")
    parser.add_argument("--full", action="store_true", help="test: 3 repeats per probe")
    parser.add_argument("--nodes-only", action="store_true", help="test: skip the routing check")
    parser.add_argument("--routing-only", action="store_true", help="test: skip the per-node sweep")
    parser.add_argument("--out", default=None, help="test: results jsonl path")
    parser.add_argument("--admin-token", default=os.environ.get("COMMON_ADMIN_TOKEN"), help="test: gateway admin token for direct link probing (or set $COMMON_ADMIN_TOKEN)")
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--version", action="store_true")
    args = parser.parse_args()
    if args.verb:
        args.verb = args.verb.lower()

    _ARGS_NO_COLOR[0] = args.no_color

    # `--legacy` is a global switch for the verbs that moved to the layer network. After `join`/`serve` it belongs to
    # join.py (a whole-model node), so it is left in `rest` for them.
    if args.verb not in ("join", "serve") and "--legacy" in (args.rest or []):
        args.rest = [a for a in args.rest if a != "--legacy"]
        args.legacy = True
    _LEGACY_GATEWAY[0] = bool(args.legacy)

    # `common update` does its own check and reports the outcome, so the silent
    # startup update is skipped for it -- otherwise the update would happen first
    # and the explicit command would then report "already up to date".
    if not args.no_update and args.verb != "update":
        self_update(force=args.force_update)

    if args.version:
        print_wordmark()
        print(dim(f"  {RELEASE} · v{VERSION} Beta"))
        print(dim("  Copyright (C) 2026 Common AI Inc — AGPL-3.0, no warranty"))
        return

    if args.help or args.verb == "help":
        cmd_help(args.rest[0] if args.rest else None)
        return

    gateway = args.gateway.rstrip("/")

    if args.verb is None:
        interactive_session(gateway, args)
        return

    if args.verb == "ask":
        # `rest` is argparse.REMAINDER, so flags typed after the verb (the README's
        # `common ask --temperature 0.7 "..."`) were sent as part of the question and
        # silently ignored. Take the ask flags that come before the question; anything
        # after the first non-flag token is the question, untouched.
        rest = list(args.rest or [])
        while rest and rest[0].startswith("-"):
            flag = rest[0]
            if flag in ("--temperature", "--model") and len(rest) > 1:
                if flag == "--temperature":
                    try:
                        args.temperature = float(rest[1])
                    except ValueError:
                        print(red(f"✗ --temperature needs a number, not '{rest[1]}'"), file=sys.stderr)
                        sys.exit(1)
                else:
                    args.model = rest[1]
                rest = rest[2:]
            elif flag.startswith("--temperature=") or flag.startswith("--model="):
                key, _, value = flag[2:].partition("=")
                if key == "temperature":
                    try:
                        args.temperature = float(value)
                    except ValueError:
                        print(red(f"✗ --temperature needs a number, not '{value}'"), file=sys.stderr)
                        sys.exit(1)
                else:
                    args.model = value
                rest = rest[1:]
            elif flag in ("--json", "--local", "-q", "--quiet", "-v", "--verbose"):
                attr = {"-q": "quiet", "-v": "verbose"}.get(flag, flag[2:])
                setattr(args, attr, True)
                rest = rest[1:]
            elif flag == "--":
                rest = rest[1:]
                break
            else:
                break
        question = " ".join(rest)
        if not question:
            print(red("✗ ask needs a question: common ask \"...\""), file=sys.stderr)
            sys.exit(1)
        compose_mode = "never" if args.no_compose else ("always" if args.compose else None)
        cmd_ask(gateway, question, args.region, args.model, args.local, args.json,
                args.quiet, args.verbose, compose=compose_mode, temperature=args.temperature)
    elif args.verb == "recommend":
        cmd_recommend(gateway, args.json, args.machines, args.ram)
    elif args.verb == "peers":
        # `rest` is argparse.REMAINDER, so anything after the verb is captured
        # there rather than parsed -- that is deliberate and load-bearing for
        # `common ask "what does --all do?"`, whose question must survive
        # intact. The cost is that a flag written after any other verb is
        # silently ignored, and `common peers --all` is the natural way to
        # type it. `peers` takes no free text, so accept either side.
        rest = args.rest or []
        cmd_peers(
            gateway,
            args.json or "--json" in rest,
            args.all or "--all" in rest or "all" in rest,
        )
    elif args.verb == "demand":
        cmd_demand(gateway, args.json)
    elif args.verb == "waitlist":
        cmd_waitlist(args.rest or [], args.json)
    elif args.verb == "status":
        cmd_status(gateway, args.json)
    elif args.verb == "whoami":
        cmd_whoami(args.json)
    elif args.verb == "privacy":
        cmd_privacy(args.json)
    elif args.verb == "contrib":
        cmd_contrib(gateway, args.json)
    elif args.verb == "config":
        cmd_config(args.json, args)
    elif args.verb == "report":
        cmd_report(gateway, args.json, args.rest, args)
    elif args.verb == "reports":
        cmd_reports(gateway, args.json, args.rest, args)
    elif args.verb == "test":
        args = _parse_test_flags(args)
        cmd_test(args.gateway.rstrip("/"), args)
    elif args.verb == "join":
        cmd_join_or_serve("join", gateway, args)
    elif args.verb == "rpc":
        print(red("✗ `common rpc` was removed: the v0.2 RPC-group prototype was replaced by the layer network."), file=sys.stderr)
        print(dim("  → common join --network    (see docs/layer-network.md)"), file=sys.stderr)
        sys.exit(2)
    elif args.verb == "serve":
        model = args.rest[0] if args.rest else args.model
        if not model:
            print(red("✗ serve needs a model: common serve <model>"), file=sys.stderr)
            sys.exit(1)
        cmd_join_or_serve("serve", gateway, args, extra_model=model)
    elif args.verb == "leave":
        cmd_leave(gateway)
    elif args.verb == "update":
        # Written after the verb, the flag lands in `rest` (REMAINDER), not in args.
        cmd_update(force=args.force_update or "--force-update" in (args.rest or []))
    else:
        print(red(f"✗ unknown command: {args.verb}"), file=sys.stderr)
        print(dim("  → common help"), file=sys.stderr)
        sys.exit(1)


class _ErrorOutput:
    """Keep a bounded copy of stderr without changing what the terminal sees."""

    def __init__(self, stream):
        self.stream = stream
        self.text = ""

    def write(self, value):
        self.text = (self.text + value)[-4000:]
        return self.stream.write(value)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _bug_report_url(error: str) -> str:
    error = re.sub(r"\x1b\[[0-9;]*m", "", error)
    error = error.replace(str(Path.home()), "~")
    # Errors can contain request URLs or credentials. Never include URL query
    # strings or common token forms in the browser's address/history.
    error = re.sub(r"(https?://)[^\s/@]+:[^\s/@]+@", r"\1[redacted]@", error)
    error = re.sub(r"(https?://[^\s?#]+)[?#][^\s]*", r"\1?[redacted]", error)
    error = re.sub(r"(?i)(bearer\s+)\S+", r"\1[redacted]", error)
    error = re.sub(r"(?i)((?:[\w-]*(?:token|password|secret)|api[_-]?key)\s*[=:]\s*)[^\s,;]+",
                   r"\1[redacted]", error)
    # Bound the encoded payload too: browser URL limits count escaped bytes.
    while len(urllib.parse.quote(error, safe="")) > 5000:
        error = error[len(error) // 4:]
    title = "CLI bug: " + (error.strip().splitlines()[-1][:100] if error.strip() else "unexpected error")
    body = (f"## Error\n```text\n{error}\n```\n\n"
            f"## Environment\n- Common: {VERSION}\n"
            f"- OS: {platform.system()} {platform.release()}\n"
            f"- Python: {platform.python_version()}\n\n"
            "## Steps to reproduce\n<!-- Describe what you were doing. Review the error for private information before submitting. -->\n")
    return f"https://github.com/{REPO}/issues/new?" + urllib.parse.urlencode({"title": title, "body": body})


def _offer_bug_report(error: str) -> None:
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        return
    try:
        print("Would you like to report this bug? [y/N] ", end="", file=sys.stderr, flush=True)
        if input().strip().lower() not in ("y", "yes"):
            return
        url = _bug_report_url(error)
        print("Opening a GitHub issue draft. Review it before submitting.", file=sys.stderr)
        try:
            opened = webbrowser.open(url)
        except Exception:
            opened = False
        if not opened:
            print(f"Open this link to report the bug:\n{url}", file=sys.stderr)
    except (EOFError, KeyboardInterrupt, OSError):
        return


def cli(run=None) -> None:
    original_stderr = sys.stderr
    captured = _ErrorOutput(original_stderr)
    sys.stderr = captured
    try:
        (run or main)()
    except SystemExit as exc:
        # argparse uses 2 for invalid usage; successful exits need no report.
        if exc.code not in (None, 0, 2):
            detail = captured.text or str(exc.code)
            if isinstance(exc.code, str):
                print(exc.code, file=original_stderr)
            _offer_bug_report(detail)
            if isinstance(exc.code, str):
                raise SystemExit(1) from None
        raise
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception:
        detail = traceback.format_exc()
        print(detail, end="", file=original_stderr)
        _offer_bug_report(detail)
        raise SystemExit(1) from None
    finally:
        sys.stderr = original_stderr


if __name__ == "__main__":
    cli()

