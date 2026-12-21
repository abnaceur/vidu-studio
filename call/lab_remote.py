"""Fixed helper sent over SSH to the 42 Abu Dhabi Ansible controller.

Only an explicit selection of leaf workstations from clusters/labN is usable.
The controller keeps all inventory variables, addresses and command output.
"""

import fcntl
import hashlib
import ipaddress
import json
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

PLAYBOOK = "reboot.yml"
PLAYBOOK_SHA = "82b93790efc15a365861991333d532da8365f20f840f378a37a62a4abdf317d9"
# This playbook travels with the fixed helper. No part of it comes from the caller.
SHUTDOWN_PLAYBOOK = b"""---
- name: Shut down a lab row
  hosts: clusters
  gather_facts: false
  become: true
  tasks:
    - name: Shut down the selected workstations
      community.general.shutdown: {}
"""
PREVIEWS = {"preview": "restart", "preview_shutdown": "shutdown"}
LABS = ("lab1", "lab2", "lab3")
HOST = re.compile(r"(lab[123])r([1-9][0-9]?)s([1-9][0-9]?)")


def run(args, timeout=30):
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        env={
            **os.environ,
            "ANSIBLE_NOCOLOR": "1",
            "ANSIBLE_STDOUT_CALLBACK": "default",
            "ANSIBLE_RETRY_FILES_ENABLED": "False",
            "LC_ALL": "C.UTF-8",
        },
        timeout=timeout,
    )


def inventory():
    result = run(["ansible-inventory", "--list"])
    result.check_returncode()
    return json.loads(result.stdout)


def validate_target(labs, machine, row):
    if not labs or len(labs) != len(set(labs)) or not set(labs) <= set(LABS):
        raise ValueError("labs")
    if machine != "":
        match = HOST.fullmatch(machine)
        if not match or tuple(labs) != (match[1],):
            raise ValueError("machine")
    if row is not None and (machine or len(labs) != 1 or type(row) is not int or not 1 <= row <= 99):
        raise ValueError("row")


def select(data, labs, machine, row=None):
    validate_target(labs, machine, row)
    if set(data["clusters"]["children"]) != set(LABS):
        raise ValueError("labs")
    requested_row = f"{labs[0]}r{row}" if row is not None else None
    addresses = {}
    for lab in labs:
        group = data[lab]
        if group.get("hosts") or not group["children"]:
            raise ValueError("structure")
        for group_name in group["children"]:
            if not re.fullmatch(lab + r"r[1-9][0-9]?", group_name) or data[group_name].get("children"):
                raise ValueError("row")
            for name in data[group_name]["hosts"]:
                if not HOST.fullmatch(name) or not name.startswith(group_name + "s") or name in addresses:
                    raise ValueError("host")
                address = str(ipaddress.IPv4Address(data["_meta"]["hostvars"][name]["ansible_host"]))
                addresses[name] = address
    if len(set(addresses.values())) != len(addresses):
        raise ValueError("duplicate")
    if requested_row:
        addresses = {k: v for k, v in addresses.items() if k.startswith(requested_row + "s")}
        if not addresses:
            raise LookupError("unknown")
    if machine:
        if machine not in addresses:
            raise LookupError("unknown")
        return {machine: addresses[machine]}
    if not addresses:
        raise ValueError("machine")
    return dict(sorted(addresses.items(), key=lambda x: tuple(map(int, re.findall(r"\d+", x[0])))))


@contextmanager
def playbook(operation):
    if operation == "restart":
        if hashlib.sha256(Path(PLAYBOOK).read_bytes()).hexdigest() != PLAYBOOK_SHA:
            raise ValueError("playbook")
        yield PLAYBOOK
    elif operation == "shutdown":
        # Keep the controller's local Ansible collection search path. The private
        # file is removed after listing hosts or running the approved plan.
        with tempfile.NamedTemporaryFile(dir=".", suffix=".yml") as book:
            book.write(SHUTDOWN_PLAYBOOK)
            book.flush()
            yield book.name
    else:
        raise ValueError("operation")


def check_limit(hosts, book):
    args = ["ansible-playbook", "--limit", ",".join(hosts), book]
    preview = run([*args, "--list-hosts"])
    preview.check_returncode()
    counts = re.findall(r"^\s*hosts \((\d+)\):\s*$", preview.stdout, re.M)
    names = [s.strip() for s in preview.stdout.splitlines() if HOST.fullmatch(s.strip())]
    if counts != [str(len(hosts))] or sorted(names) != sorted(hosts):
        raise ValueError("changed")
    return args


def run_plan(addresses, approved, operation="restart"):
    hosts = list(addresses)
    if not hosts or any(not HOST.fullmatch(h) for h in hosts):
        raise ValueError("target")
    if operation == "shutdown" and len({h.split("s")[0] for h in hosts}) != 1:
        raise ValueError("row")
    book_sha = PLAYBOOK_SHA if operation == "restart" else hashlib.sha256(SHUTDOWN_PLAYBOOK).hexdigest()
    plan = [operation, book_sha, addresses]
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    if approved is not None and digest != approved:
        return {"error": "changed"}
    with playbook(operation) as book:
        args = check_limit(hosts, book)
        if approved is None:
            return {"hosts": hosts, "digest": digest}
        # Both operations use the same lock, including across server processes.
        with open(PLAYBOOK, "rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"error": "busy"}
            # No retry on command failure. A host without a recap is unverified.
            result = run([*args, "--forks", "16"], 3600)
    done = []
    for line in result.stdout.partition("PLAY RECAP")[2].splitlines():
        name, _, stats = line.partition(":")
        fields = dict(re.findall(r"(\w+)=(\d+)", stats))
        if (
            name.strip() in addresses
            and fields.get("unreachable") == fields.get("failed") == "0"
            and fields.get("changed") == "1"
        ):
            done.append(name.strip())
    return {"hosts": hosts, "confirmed": done}


def dispatch(request):
    os.chdir("/opt/ansiblecluster")
    action = request["action"]
    row = request.get("row")
    operation = PREVIEWS.get(action, action)
    if operation == "shutdown" and row is None:
        raise ValueError("row")
    hosts = select(inventory(), request["labs"], request["machine"], row)
    if action == "inventory":
        return {"hosts": list(hosts)}
    if action == "ansible":
        p = run(["ansible", ",".join(hosts), "-m", "ansible.builtin.ping", "-o", "-T", "5", "-f", "16"], 270)
        states = dict(re.findall(r"^(lab\d+r\d+s\d+) \| (SUCCESS|FAILED|UNREACHABLE)", p.stdout, re.M))
        if set(states) != set(hosts):
            raise ValueError("partial")
        return {
            "hosts": list(hosts),
            "reachable": [n for n in hosts if states[n] == "SUCCESS"],
            "failed": [n for n in hosts if states[n] == "FAILED"],
        }
    if action in PREVIEWS:
        return run_plan(hosts, None, operation)
    if action in PREVIEWS.values() and re.fullmatch("[0-9a-f]{64}", request["approval"]):
        return run_plan(hosts, request["approval"], operation)
    raise ValueError("unknown action")


def main(request):
    try:
        result = dispatch(request)
    except LookupError as exc:
        result = {"error": "unknown" if str(exc) == "unknown" else "inventory"}
    except ValueError:
        result = {"error": "inventory"}
    except Exception:
        result = {"error": "unavailable"}
    print(json.dumps(result))
