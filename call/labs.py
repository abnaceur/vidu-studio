"""Flash's private lab controls. Provider responses and web content never enter this module."""

import asyncio
import json
import re
import secrets
import time
from dataclasses import dataclass, replace
from pathlib import Path

from . import lab_remote

ID = "flash"
LABS = lab_remote.LABS
PREVIEWS = lab_remote.PREVIEWS
OPERATIONS = PREVIEWS.values()
_HELPER = Path(lab_remote.__file__).read_bytes()
SSH = (
    "ssh",
    "-T",
    "-p",
    "4222",
    "-oBatchMode=yes",
    "-oStrictHostKeyChecking=yes",
    "-oForwardAgent=no",
    "-oClearAllForwardings=yes",
    "-oConnectTimeout=9",
    "-oServerAliveInterval=15",
    "-oServerAliveCountMax=3",
    "root@ansiblecluster.42abudhabi.ae",
    "python3 -",
)
TTL = 120
CHECK_TTL = 120
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen".split()
SCOPE_HELP = (
    "Which machines? Say all labs, labs one and three, lab one row two, or lab one row two seat five."
)
ROW_HELP = "Name one lab and one row, for example, lab one row two."
RESTART = r"(?:reboot|restart|power cycle|re start)"
SHUTDOWN = r"(?:shutdown|power ?off|turn off)"
POWER = rf"(?:{RESTART}|{SHUTDOWN})"
NOUN = r"(?:workstation|machine|computer|desktop|pc|system|host)"


@dataclass(frozen=True)
class Target:
    labs: tuple
    machine: str = ""
    row: int | None = None

    def __post_init__(self):
        lab_remote.validate_target(self.labs, self.machine, self.row)

    def contains(self, name):
        match = lab_remote.HOST.fullmatch(name)
        return (
            match
            and match[1] in self.labs
            and (self.row is None or int(match[2]) == self.row)
            and (not self.machine or name == self.machine)
        )

    @property
    def label(self):
        if self.row is not None:
            return f"Lab {self.labs[0][3:]}, row {self.row}"
        return self.machine or (
            "All labs" if self.labs == LABS else " + ".join("Lab " + x[3:] for x in self.labs)
        )


@dataclass(frozen=True)
class Review:
    operation: str
    target: Target
    hosts: tuple
    digest: str
    code: str
    expires: float


@dataclass(frozen=True)
class ScopeRequest:
    action: str
    expires: float
    row_only: bool


@dataclass(frozen=True)
class Check:
    """One call's last complete reachability check. Never used to authorize a power action."""

    target: Target
    data: dict
    when: float
    focus: Target
    metric: str
    percentage: bool

    def subset(self, target):
        if target == self.target:
            return self.data
        if (
            self.target.row is not None
            or self.target.machine
            or not set(target.labs) <= set(self.target.labs)
        ):
            return None
        data = {
            key: [h for h in self.data[key] if target.contains(h)]
            for key in ("hosts", "reachable", "failed")
        }
        return data if data["hosts"] else None

    def counts(self):
        """Provide only aggregate evidence to the conversation, never host lists or approvals."""
        data = self.subset(self.focus)
        totals = []
        for lab in self.focus.labs:
            hosts = {h for h in data["hosts"] if h.startswith(lab)}
            online = len(hosts.intersection(data["reachable"]))
            failed = len(hosts.intersection(data["failed"]))
            totals.append(
                dict(
                    lab=lab,
                    total=len(hosts),
                    reachable=online,
                    unreachable=len(hosts) - online - failed,
                    failed=failed,
                )
            )
        return dict(
            secondsAgo=int(time.monotonic() - self.when),
            row=self.focus.row,
            singleWorkstation=bool(self.focus.machine),
            lastMetric=self.metric,
            counts=totals,
        )


class LabError(Exception):
    pass


async def remote(action, target, approval=""):
    request = dict(
        action=action, labs=target.labs, machine=target.machine, row=target.row, approval=approval
    )
    # The program is fixed. Encode data separately and keep all user text out
    # of SSH arguments, shell commands, inventory expressions and playbook paths.
    source = _HELPER + b"\nmain(json.loads(" + repr(json.dumps(request)).encode() + b"))\n"
    proc = None
    try:
        async with asyncio.timeout(3730 if action in OPERATIONS else 325 if action == "ansible" else 80):
            proc = await asyncio.create_subprocess_exec(
                *SSH,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            output, _ = await proc.communicate(source)
            if proc.returncode or len(output) > 64000:
                raise ValueError
            result = json.loads(output)
            if not isinstance(result, dict):
                raise ValueError
            if "error" in result:
                errors = {
                    "changed": "The approved plan changed. Request a fresh preview.",
                    "busy": "A restart or shutdown is already running. Please check its status.",
                    "unknown": (
                        f"No workstations were found in {target.label}. Check the lab and row numbers."
                        if target.row is not None
                        else "That machine isn't in the selected lab. Please check its row and seat."
                    ),
                    "inventory": "The inventory or playbook no longer matches the verified setup.",
                }
                if result["error"] in errors:
                    raise LabError(errors[result["error"]])
                raise ValueError
            hosts = result["hosts"]
            if (
                not isinstance(hosts, list)
                or not hosts
                or len(set(hosts)) != len(hosts)
                or not all(target.contains(h) for h in hosts)
            ):
                raise ValueError
            keys = (
                ("confirmed",)
                if action in OPERATIONS
                else ("reachable", "failed")
                if action == "ansible"
                else ()
            )
            for key in keys:
                members = result[key]
                if (
                    not isinstance(members, list)
                    or len(set(members)) != len(members)
                    or not set(members) <= set(hosts)
                ):
                    raise ValueError
            if action == "ansible" and not set(result["reachable"]).isdisjoint(result["failed"]):
                raise ValueError
            if action in PREVIEWS and not re.fullmatch("[0-9a-f]{64}", result["digest"]):
                raise ValueError
            return result
    except (OSError, TimeoutError, ValueError, TypeError, KeyError):
        if action in OPERATIONS:
            raise LabError(
                f"The {action} outcome is unknown. Check the machines before trying again."
            ) from None
        raise LabError(
            "I couldn't verify the lab controller. Check the campus network or VPN and SSH connection."
        ) from None
    finally:
        if proc and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()


def normalize(text):
    text = text.casefold().replace("’", "'").replace("&", " and ")
    text = re.sub(r"\bshut[ -]+down\b", "shutdown", text)
    text = re.sub(r"\b(are|is|was|were)n't\b", r"\1 not", text)
    text = re.sub(r"\b(?:can't|cannot|can not|couldn't|could not) be reached\b", "not reachable", text)
    text = re.sub(r"\b(" + "|".join(NUMBERS) + r")\b", lambda m: str(NUMBERS.index(m[0])), text)
    # The recognizer may add a comma after "confirm" or between spoken digits.
    text = re.sub(r"^confirm,\s*(?=restart |shutdown )", "confirm ", text)
    if text.startswith(("confirm restart ", "confirm shutdown ")):
        text = re.sub(r"(?<=\d)\s*[,-]\s*(?=\d)", " ", text)
    text = re.sub(r"[,;]+", " and ", text)
    text = re.sub(r"\b(lab|cluster|row|seat)\s*(?:number|no\.?|#)\s*(?=\d)", r"\1 ", text)
    text = re.sub(r"\b(?:labs?|clusters?)\s*(?=\d)", "lab ", text)
    text = re.sub(r"\b(?:and\s+)+and\b", "and", text)
    return " ".join(text.strip(" .?!").split())


def parse_target(text):
    # Consume the entire requested target. Never widen an incomplete workstation
    # or an exclusion to its enclosing lab.
    s = re.sub(r"^(?:please |the |for |in |of )+|(?: please| now| for me)+$", "", text)
    single = bool(re.match(NOUN + r" ", s))
    s = re.sub(r"^(?:all (?:the )?)?" + NOUN + r"s? (?:in |of |from |on |at )?(?:the )?", "", s)
    s = re.sub(r"^all the ", "all ", s)
    s = re.sub(r"^all (?:in |of )?(?=lab [123])", "", s)
    # Accept both "lab 1 row 2" and "row 2 in lab 1". Match the whole
    # request so an incomplete seat or second row can never become a row plan.
    s = re.sub(r"^row\s*([0-9]{1,2}) (?:in |of |at |and )?(lab [1-3])$", r"\2 row \1", s)
    location = re.fullmatch(
        r"lab ([1-3])(?: and)?\s*(?:row|r)\s*([0-9]{1,2})"
        r"(?:(?: and)?\s*(?:seat|station|workstation|machine|computer|pc|s)\s*([0-9]{1,2}))?",
        s,
    )
    if location:
        lab = "lab" + location[1]
        row = int(location[2])
        if not row:
            return None
        if location[3] is None:
            return None if single else Target((lab,), row=row)
        seat = int(location[3])
        return Target((lab,), f"{lab}r{row}s{seat}") if seat else None
    if single:
        return None
    if re.fullmatch(r"(?:all|every)(?: 3)? (?:labs?|clusters?|" + NOUN + r"s?)|all 3", s):
        return Target(LABS)
    if not re.match(r"^(?:labs?|clusters?) ", s):
        return None
    s = s.split(" ", 1)[1]
    if re.fullmatch(r"[123](?: and (?:lab )?[123]){0,2}", s):
        return Target(tuple(lab for lab in LABS if lab[-1] in s))
    return None


# Only the caller's direct requests can enter the lab controller. In particular,
# "how does a restart work?" and "check lab 1" take different paths.
REQUEST = re.compile(
    r"^(?:(?:hi |hey )?flash(?: and)? )?(?:please )?"
    r"(?:(?:can|would|could|will) you (?:please )?|i (?:want|need) you to )?"
)
PERCENT = re.compile(r"\b(?:percent(?:age)?s?|per cent|proportion|fraction|share|ratio)\b|%")
OFFLINE = re.compile(
    r"\b(?:not (?:currently )?(?:reachable|online|responding|connected|available|up)|"
    r"unreachable|offline|down|disconnected|unresponsive|unavailable|not responding)\b"
)
ONLINE = re.compile(r"\b(?:online|up|reachable|responding|connected|available|active|running)\b")
FRESH = re.compile(r"\b(?:now|again|update|refresh|recheck|re-check|latest|currently|current|fresh)\b")
LAB_REFERENCE = re.compile(r"\b(?:labs?|clusters?|workstations?|machines?|computers?|pcs?|ansible)\b")
FOLLOW_UP = re.compile(r"(?:how about|and|what about|just|only) (.+)")
REPEAT = re.compile(r"(?:check again|refresh|re-?check)(?: (?:them|it))?")
COUNT_FOLLOWUP = re.compile(r"how many (?:of (?:them|those|these) )?(?:are|were) ")
COMPARE = re.compile(r"\b(?:compare|highest|lowest|most|fewest|least|best|worst)\b")


# Limit implicit campus-wide checks to lab status language. Additional content (a
# hypothetical, another subject, an example with its own counts) goes to chat.
CHECK_WORDS = frozenset(
    """
    a abu across active again all and ansible any are as at available be by calculate campus
    best can cent check checks cluster clusters compare computer computers configured connected connectivity
    count counts current currently desktop desktops dhabi disconnected display do down each
    every failed fewest for fraction fresh from give has have health highest host hosts how in installed
    inventory is it lab labs last latest least list lowest machine machines many me most much not now number of
    off offline on online only our out pc pcs per percent percentage percentages ping please
    proportion r ratio reachability reachable re recheck refresh report responding right row
    rows running s seat seats share show station status still system systems tell that the
    there these they those them today total unavailable unreachable unresponsive up using
    was we were what which with workstation workstations worst
""".split()
)


def read_intent(s, previous):
    if target := parse_target(re.sub(r"^(?:check|ping|re-?check|refresh) ", "", s)):
        return "ansible", target
    if previous and (follow := FOLLOW_UP.fullmatch(s)):
        if target := parse_target(follow[1]):
            return "ansible", target
    if previous and REPEAT.fullmatch(s):
        return "ansible", previous

    percentage = PERCENT.search(s)
    if previous and re.fullmatch(
        r"(?:and |what |what's |what is |what about |how much |in |as |the |a )*"
        r"(?:percent(?:age)?s?|per cent|%)(?: (?:is that|of them))?",
        s,
    ):
        return "ansible", previous
    s = re.sub(r"^check (?:if|whether) ", "check ", s)
    s = re.sub(
        r"^(of|out of) all (?:the )?" + NOUN + r"s (?:and )?how many ",
        "how many machines across all labs ",
        s,
    )
    s = re.sub(r"^(?:in |as )?(?:a )?(?:percent(?:age)?s?|per cent|%)(?: and)? ", "", s)
    s = re.sub(r"(?: and)? (?:in |as a )(?:percent(?:age)?s?|per cent|%)$", "", s)
    if re.search(r"\b(?:except|excluding|exclude|specific|selected)\b", s) and LAB_REFERENCE.search(s):
        return "clarify", None
    if not set(re.findall(r"[a-z]+", s)) <= CHECK_WORDS or s.startswith("what is a "):
        return None, None

    direct = re.match(
        r"^(?:check|show|give me|tell me|list|count|ping|report|refresh|re-?check|display|calculate|compare)\b",
        s,
    )
    question = re.match(
        r"^(?:how many|how much|which|what|is|are|and|lab|cluster|inventory|machine count|status|reachability|percentage)\b",
        s,
    )
    if not (direct or question):
        return None, None
    status = (
        OFFLINE.search(s)
        or ONLINE.search(s)
        or re.search(r"\b(?:connectivity|reachability|health|status|ping|failed checks?)\b", s)
    )
    inventory = re.search(r"\b(?:inventory|installed|total|configured|do we have|machine counts?)\b", s)
    count = re.search(r"\bhow many (?:machines|computers|workstations|pcs)\b", s)
    lab = re.search(r"\b(?:labs?|clusters?)\b", s)
    subject = LAB_REFERENCE.search(s)
    reference = previous and re.search(r"\b(?:them|those|that|they|these|there|it)\b", s)
    if not (
        (subject and (direct or status))
        or (lab and (count or percentage))
        or (inventory and (direct or count or lab or s.startswith(("inventory", "machine count"))))
        or (percentage and status)
        or (reference and (status or percentage))
        or (previous and status and COUNT_FOLLOWUP.match(s))
    ):
        return None, None

    action = "inventory" if (inventory or count) and not status else "ansible"
    sel = re.search(r"\b(?:(?:labs?|clusters?) \d|rows?\b|row\d|seat\b)", s)
    if sel:
        scope = re.sub(
            r"\s+(?:(?:are|is|currently|right|by|the|please|for|me|now|today|still|were|was|not|"
            r"online|offline|up|down|reachable|unreachable|responding|active|running|connected|"
            r"status|only|using|ansible|available|machines|workstations|computers|total|inventory)\s*)+$",
            "",
            s[sel.start() :],
        )
        return action, parse_target(scope)
    s = re.sub(r"\b(?:42 abu dhabi|all 3 labs)\b", "labs", s)
    if re.search(r"\d", s):
        return None, None
    if previous and not lab and not re.search(r"\b(?:all|every)\b", s) and (percentage or status):
        return action, previous
    return action, Target(LABS)


def intent(text, previous=None, *, last_check=None):
    s = normalize(text)
    request = REQUEST.sub("", s)
    if re.match(
        r"^(?:create|schedule|start|end|delete|cancel|manage|launch|open|close|register for) "
        r"(?:(?:an?|the|my|our|new) )*exam(?:s|ination|inations)?\b",
        request,
    ):
        return "exam", None
    if re.match(r"^(?:confirm|approve) (?:restart|shutdown|reboot)\b", request) or re.fullmatch(
        r"(?:confirm|approve) [0-9 ]+", request
    ):
        return "confirm", None
    if re.fullmatch(
        rf"(?:(?:what(?:'s| is)|show|check) )?(?:the )?(?:{POWER} (?:status|progress|results?)"
        rf"|(?:status|progress|results?) of (?:the )?{POWER})"
        rf"|(?:did|has|is) (?:the )?{POWER} (?:succeed|work|finish|finished|done|complete|completed|running)",
        request,
    ):
        return ("shutdown_job" if re.search(SHUTDOWN, request) else "job"), None
    if power := re.fullmatch(rf"({POWER})(?: (.*))?", request):
        shutdown = bool(re.fullmatch(SHUTDOWN, power[1]))
        scope = power[2] or ""
        if scope in ("them", "it", "those labs", "that lab", "that row", "this row", "those machines"):
            target = previous
            if target and scope in ("that lab", "those labs"):
                if (
                    target.machine
                    or target.row is not None
                    or (scope == "that lab" and len(target.labs) != 1)
                ):
                    target = None
            if target and scope.endswith(" row") and target.row is None:
                target = None
        else:
            target = parse_target(scope)
            if (
                scope
                and not target
                and not (LAB_REFERENCE.search(scope) or re.search(r"\brows?\b|\d", scope))
            ):
                return None, None
        if shutdown:
            return "preview_shutdown", target if target and target.row is not None else None
        return "preview", target
    if re.match(
        r"^(?:delete|wipe|reset|install|update|sudo|run|ssh|connect to)\b", request
    ) and LAB_REFERENCE.search(request):
        return "unsupported", None
    # Power targets and reachability results have independent conversational scopes.
    return read_intent(request, last_check)


def percent(count, total):
    # Compute from the workstation totals, never an average of lab percentages.
    return f"{100 * count / total:.2f}".rstrip("0").rstrip(".") + "%" if total else "n/a"


def report(target, data, action, *, metric="reachable", percentage=False, by_lab=False):
    hosts = data["hosts"]
    good = set(
        hosts if action == "inventory" else data["confirmed" if action in OPERATIONS else "reachable"]
    )
    failed = set(data.get("failed", []))
    rows = []
    for lab in target.labs:
        selected = [h for h in hosts if h.startswith(lab)]
        rows.append(
            dict(
                lab=target.label if target.row is not None else "Lab " + lab[3:],
                total=len(selected),
                success=len(good.intersection(selected)),
                missing=[n for n in selected if n not in good and n not in failed],
                failed=[n for n in selected if n in failed],
            )
        )
    card = dict(kind=action, label=target.label, rows=rows, hosts=hosts)
    if action == "ansible":
        for row in rows:
            count = len(row["missing"]) if metric == "unreachable" else row["success"]
            row["count"] = count
            row["percent"] = percent(count, row["total"])
        count = sum(row["count"] for row in rows)
        total = len(hosts)
        rate = percent(count, total)
        card.update(metric=metric, summary=f"{count} of {total} {metric} ({rate})")
    if action in OPERATIONS:
        outcome = "shutdown requests" if action == "shutdown" else "restarts"
        where = f" in {target.label}" if target.row is not None else ""
        text = f"Ansible confirmed {len(good)} of {len(hosts)} {outcome}{where}."
        if len(good) < len(hosts):
            text += " Please check the remaining machines before trying again."
    elif action == "ansible" and (percentage or (metric == "unreachable" and not target.machine)):
        where = "across all labs" if target.labs == LABS else "in " + target.label.replace(" + ", " and ")
        if total == 1:
            text = f"{target.label} had {rate} {metric} ({count} of 1)."
        else:
            verb = "was" if count == 1 else "were"
            text = f"{count} of {total} machines {where} {verb} {metric}. That’s {rate}."
        if by_lab and len(rows) > 1:
            text += " " + " ".join(f"{r['lab']} had {r['percent']} {metric}." for r in rows)
        if failed:
            text += f" {len(failed)} checks failed separately."
    elif target.machine:
        lab, row, seat = re.findall(r"\d+", target.machine)
        text = f"Lab {lab}, row {row}, seat {seat}" + (
            " is in the inventory."
            if action == "inventory"
            else " responded to Ansible."
            if good
            else " failed the Ansible check."
            if failed
            else " was unreachable from Ansible."
        )
    elif action == "inventory":
        text = "The inventory lists " + ", ".join(f"{r['total']} machines in {r['lab']}" for r in rows) + "."
    else:
        text = " ".join(f"{r['lab']} has {r['success']} of {r['total']} machines reachable." for r in rows)
        if len(rows) > 1:
            text = f"Ansible reached {len(good)} of {len(hosts)} machines. " + text
        if failed:
            text += f" {len(failed)} checks failed separately."
    return text, card


class Controller:
    """One power operation at a time. Hang-up cannot undo a dispatch."""

    def __init__(self, runner=remote):
        self.run = runner
        self.job = None
        self.jobs = {}
        self.active_check = None
        self.last_started = None

    async def inspect(self, action, target):
        if action != "ansible":
            return await self.run(action, target)
        if self.active_check and not self.active_check.done():
            if target != self.check_target:
                raise LabError("A different lab check is already running. Try again shortly.")
        else:
            self.check_target = target
            self.active_check = asyncio.create_task(self.run(action, target))
            self.active_check.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        return await asyncio.shield(self.active_check)

    async def _execute(self, review):
        try:
            data = await self.run(review.operation, review.target, review.digest)
            if tuple(data["hosts"]) != review.hosts:
                raise LabError(
                    f"The {review.operation} result didn't match the approved machines. Check them before trying again."
                )
            return report(review.target, data, review.operation)
        except LabError as e:
            return str(e), None

    def status(self, operation):
        if operation not in self.jobs:
            return f"No {operation} has been requested since the server started.", None
        label, job = self.jobs[operation]
        if not job.done():
            return f"The {operation} for {label} is still running.", None
        text, card = job.result()
        return f"Last {operation} for {label}. " + text, card

    async def dispatch(self, review):
        if review.operation not in OPERATIONS or (
            review.operation == "shutdown" and review.target.row is None
        ):
            return "Invalid action or target. Request a fresh preview.", None
        if self.job and not self.job.done():
            return f"A {self.operation} is already in progress. I didn't start a second action.", None
        if review.expires <= time.monotonic() or (
            self.last_started and review.expires - TTL <= self.last_started
        ):
            return "That preview is out of date. Request a fresh one.", None
        self.last_started = time.monotonic()
        self.operation = review.operation
        self.job = asyncio.create_task(self._execute(review))
        self.jobs[review.operation] = review.target.label, self.job
        return await asyncio.shield(self.job)


class Manager:
    """Only the signed-in Flash call's own voice or text can approve its plan."""

    def __init__(self, controller):
        self.controller = controller
        self.pending = None
        self.previous = None
        self.ask_scope = None
        self.check = None

    def recent_check(self):
        if self.check and self.check.when > max(
            time.monotonic() - CHECK_TTL, self.controller.last_started or 0
        ):
            return self.check

    def context_for(self, text):
        check = self.recent_check()
        if check and re.search(
            r"\b(?:labs?|clusters?|machines?|workstations?|row|unreachable|reachable|"
            r"those|these|them|they|results?|checks?|percent(?:age)?s?|what if)\b|%"
            r"|^(?:why|how come|what does that mean|how did you (?:calculate|get) that)[?!. ]*$",
            text,
            re.I,
        ):
            return dict(currentCallerMessage=text, lastLabCheck=check.counts())

    async def answer(self, text, show):
        pending, self.pending = self.pending, None
        asking, self.ask_scope = self.ask_scope, None
        busy = self.controller.job and not self.controller.job.done()
        s = normalize(text)
        no_change = f"No {pending.operation} was sent." if pending else "No restart or shutdown was sent."
        if (pending or asking or busy or re.search(r"\b(?:restart|shutdown|reboot)\b", s)) and re.fullmatch(
            r"(?:cancel|stop|never mind|nevermind|no|abort)(?: the)?(?: restart| reboot| shutdown| that)?", s
        ):
            self.previous = None
            if busy:
                op = self.controller.operation
                return f"A {op} was already dispatched. It cannot be recalled. Ask for {op} status."
            return "Canceled. " + no_change
        if pending and s in ("yes", "confirm", "do it", "go ahead", "proceed"):
            return "I need the code shown with a fresh preview. " + no_change
        check = self.recent_check()
        action, target = intent(text, self.previous, last_check=self.check.focus if self.check else None)
        if asking and asking.expires > time.monotonic() and (selection := parse_target(s)):
            action, target = asking.action, selection
            if asking.row_only and target.row is None:
                return ROW_HELP
        if not action:
            self.previous = None
            return None
        if action == "exam":
            return "I can help you study or draft practice questions. I can’t manage campus exams."
        if action == "unsupported":
            return "I can explain how that works. My lab controls cover inventory, reachability, restarts and single-row shutdowns."
        if action == "clarify":
            return "I can check machines, preview a restart or shut down one row. " + ROW_HELP
        if action in ("job", "shutdown_job"):
            result, card = self.controller.status("shutdown" if action == "shutdown_job" else "restart")
            if card:
                await show(**card)
            return result
        if action == "confirm":
            match = re.fullmatch(r"confirm (restart|shutdown) ([0-9 ]+)", s)
            if (
                not pending
                or not match
                or match[1] != pending.operation
                or match[2].replace(" ", "") != pending.code
                or pending.expires <= time.monotonic()
            ):
                return "That confirmation is invalid or expired. " + no_change
            await show(kind="working", label="Verifying the approved targets")
            result, card = await self.controller.dispatch(pending)
            if card:
                await show(**card)
            return result
        operation = PREVIEWS.get(action)
        if not target:
            self.previous = None
            if operation:
                row_only = operation == "shutdown" or bool(re.search(r"\brows?\b", s))
                self.ask_scope = ScopeRequest(action, time.monotonic() + TTL, row_only)
                return f"I need an exact target for the {operation} preview. " + (
                    ROW_HELP if row_only else SCOPE_HELP
                )
            return SCOPE_HELP
        if operation and busy:
            op = self.controller.operation
            return f"A {op} is in progress. Ask for {op} status."
        request = REQUEST.sub("", s)
        followup = (
            action == "ansible"
            and self.check
            and (FOLLOW_UP.fullmatch(request) or REPEAT.fullmatch(request) or COUNT_FOLLOWUP.match(request))
        )
        compare = action == "ansible" and COMPARE.search(s) and re.search(r"\b(?:labs?|clusters?)\b", s)
        percentage = bool(PERCENT.search(s) or (followup and self.check.percentage))
        metric = "unreachable" if OFFLINE.search(s) else "reachable"
        if self.check and (percentage or followup) and not (OFFLINE.search(s) or ONLINE.search(s)):
            metric = self.check.metric
        data = None
        if action == "ansible" and check and (percentage or followup or compare) and not FRESH.search(s):
            data = check.subset(target)
        reused = data is not None
        if not reused:
            await show(
                kind="working",
                label={
                    "ansible": "Checking Ansible reachability",
                    "inventory": "Reading inventory",
                    "preview": "Checking restart targets",
                    "preview_shutdown": "Checking shutdown targets",
                }[action]
                + " · "
                + target.label,
            )
            try:
                data = await self.controller.inspect(action, target)
            except LabError as e:
                self.previous = self.check = None
                return str(e)
        self.previous = (
            None
            if percentage
            or compare
            or metric == "unreachable"
            or re.search(r"\b(?:failed|missing|which)\b", s)
            else target
        )
        if action != "ansible":
            self.check = None
        if operation:
            hosts = tuple(data["hosts"])
            code = str(secrets.randbelow(9000) + 1000)
            self.pending = Review(operation, target, hosts, data["digest"], code, time.monotonic() + TTL)
            await show(
                kind="preview", operation=operation, label=target.label, hosts=hosts, code=code, ttl=TTL
            )
            count = "1 machine" if len(hosts) == 1 else f"{len(hosts)} machines"
            subject = f"{count} in {target.label.replace(' + ', ' and ').lower()}"
            if target.machine:
                lab, row, seat = re.findall(r"\d+", target.machine)
                subject = f"lab {lab}, row {row}, seat {seat}"
            verb = "Shut down" if operation == "shutdown" else "Restart"
            return (
                f"{verb} {subject}? Unsaved work could be lost. Review the targets and confirm on screen, "
                f"or say confirm {operation} followed by the four digits."
            )
        if action == "ansible":
            self.check = (
                replace(check, focus=target, metric=metric, percentage=percentage)
                if reused
                else Check(target, data, time.monotonic(), target, metric, percentage)
            )
        result, card = report(
            target,
            data,
            action,
            metric=metric,
            percentage=percentage,
            by_lab=bool(re.search(r"\b(?:each|every|by|per) lab\b", s)),
        )
        if reused:
            result = "From the last check, " + result
        await show(**card)
        if compare:
            # Let the conversation explain the comparison using only the counts
            # from this check. The next step in the call is context_for().
            return None
        return result
