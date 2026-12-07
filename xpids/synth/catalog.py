"""Behaviour catalog for the synthetic provenance benchmark.

Benign programs are described by small behaviour profiles (files read and
written, network peers, child programs), and attacks by ordered step lists
over named roles. All names are synthetic. External addresses come from the
RFC 5737 documentation ranges (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24)
and internal ones from RFC 1918 space, so no generated record refers to a real
host.

Path templates may contain ``{n}`` (replaced by a fresh number for every use,
giving per-instance temporary files) and, in attack steps, ``{tag}`` (replaced
by a per-chain random tag, marking files the attack creates).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Tuple

from xpids.graph import EventType


@dataclass(frozen=True)
class Peer:
    """A network endpoint a program talks to and how the flow is opened."""

    address: str
    port: str
    opener: EventType = EventType.CONNECT


@dataclass(frozen=True)
class ProgramProfile:
    """Typical behaviour of one benign program.

    ``events`` bounds the number of activities a single instance performs;
    ``weight`` is its relative frequency among top-level sessions.
    """

    exec_name: str
    binary: str
    cmdlines: Tuple[str, ...]
    reads: Tuple[str, ...] = ()
    writes: Tuple[str, ...] = ()
    peers: Tuple[Peer, ...] = ()
    children: Tuple[str, ...] = ()
    events: Tuple[int, int] = (3, 8)
    weight: float = 1.0

    def activity_kinds(self) -> Tuple["Activity", ...]:
        """Activities this program can perform, in a fixed order."""
        kinds = []
        if self.reads:
            kinds.append(Activity.READ)
        if self.writes:
            kinds.append(Activity.WRITE)
        if self.peers:
            kinds.append(Activity.NETWORK)
        if self.children:
            kinds.append(Activity.SPAWN)
        return tuple(kinds)


class Activity(Enum):
    """Kind of action a benign process takes in one step."""

    READ = "read"
    WRITE = "write"
    NETWORK = "network"
    SPAWN = "spawn"


ACTIVITY_WEIGHTS: Dict[Activity, float] = {
    Activity.READ: 4.0,
    Activity.WRITE: 2.0,
    Activity.NETWORK: 2.0,
    Activity.SPAWN: 1.0,
}

INTERNAL_CLIENTS: Tuple[str, ...] = tuple(f"10.0.1.{i}" for i in range(10, 30))

BENIGN_PROGRAMS: Tuple[ProgramProfile, ...] = (
    ProgramProfile(
        "sshd", "/usr/sbin/sshd", ("sshd -D",),
        reads=("/etc/ssh/sshd_config", "/etc/passwd", "/etc/ssh/ssh_host_ed25519_key"),
        writes=("/var/log/auth.log",),
        peers=tuple(Peer(a, "22", EventType.ACCEPT) for a in INTERNAL_CLIENTS[:6]),
        children=("bash",), events=(3, 6), weight=1.0,
    ),
    ProgramProfile(
        "bash", "/bin/bash", ("bash", "bash -l"),
        reads=("/home/user/.bashrc", "/etc/profile", "/etc/bash.bashrc"),
        writes=("/home/user/.bash_history",),
        children=("ls", "cat", "vim", "python3", "tar", "curl"), events=(3, 7), weight=1.5,
    ),
    ProgramProfile(
        "cron", "/usr/sbin/cron", ("cron -f",),
        reads=("/etc/crontab", "/var/spool/cron/user", "/etc/cron.d/sysstat"),
        children=("logrotate", "tar"), events=(2, 5), weight=0.8,
    ),
    ProgramProfile(
        "logrotate", "/usr/sbin/logrotate", ("logrotate /etc/logrotate.conf",),
        reads=("/etc/logrotate.conf", "/var/log/syslog", "/var/log/nginx/access.log"),
        writes=("/var/log/syslog.1", "/var/log/nginx/access.log.1"), events=(2, 5), weight=0.4,
    ),
    ProgramProfile(
        "nginx", "/usr/sbin/nginx", ("nginx: worker process",),
        reads=("/etc/nginx/nginx.conf", "/var/www/html/index.html", "/var/www/html/app.js"),
        writes=("/var/log/nginx/access.log",),
        peers=tuple(Peer(a, "443", EventType.ACCEPT) for a in INTERNAL_CLIENTS),
        events=(4, 9), weight=2.0,
    ),
    ProgramProfile(
        "postgres", "/usr/lib/postgresql/bin/postgres", ("postgres: user appdb",),
        reads=("/var/lib/postgresql/data/base/16384/1259", "/var/lib/postgresql/data/global/pg_control"),
        writes=("/var/lib/postgresql/data/pg_wal/000000010000000000000001",),
        peers=tuple(Peer(a, "5432", EventType.ACCEPT) for a in INTERNAL_CLIENTS[10:14]),
        events=(3, 8), weight=1.2,
    ),
    ProgramProfile(
        "python3", "/usr/bin/python3", ("python3 app.py", "python3 -m report"),
        reads=("/usr/lib/python3/os.py", "/home/user/project/app.py", "/home/user/project/config.yaml"),
        writes=("/home/user/project/out-{n}.csv",),
        peers=(Peer("10.0.0.40", "8000"),), events=(3, 7), weight=1.0,
    ),
    ProgramProfile(
        "vim", "/usr/bin/vim", ("vim notes.txt",),
        reads=("/home/user/notes.txt", "/home/user/.vimrc"),
        writes=("/home/user/notes.txt", "/home/user/.viminfo"), events=(2, 4), weight=0.5,
    ),
    ProgramProfile(
        "ls", "/bin/ls", ("ls -la",),
        reads=("/etc/ld.so.cache", "/etc/nsswitch.conf"), events=(1, 3), weight=0.3,
    ),
    ProgramProfile(
        "cat", "/bin/cat", ("cat /etc/hosts",),
        reads=("/etc/hosts", "/home/user/notes.txt"), events=(1, 2), weight=0.3,
    ),
    ProgramProfile(
        "tar", "/bin/tar", ("tar czf backup.tgz project",),
        reads=("/home/user/project/app.py", "/home/user/project/config.yaml"),
        writes=("/var/backups/project-{n}.tgz",), events=(2, 5), weight=0.4,
    ),
    ProgramProfile(
        "curl", "/usr/bin/curl", ("curl -O https://mirror.example/pkg",),
        reads=("/etc/ssl/certs/ca-certificates.crt",),
        writes=("/tmp/download-{n}",),
        peers=(Peer("198.51.100.10", "443"),), events=(2, 4), weight=0.5,
    ),
    ProgramProfile(
        "thunderbird", "/usr/lib/thunderbird/thunderbird", ("thunderbird",),
        reads=("/home/user/.thunderbird/prefs.js", "/home/user/.thunderbird/Mail/Inbox"),
        writes=("/home/user/.thunderbird/Mail/Inbox", "/home/user/Downloads/report-{n}.pdf"),
        peers=(Peer("10.0.0.25", "993"), Peer("10.0.0.25", "587")), events=(3, 7), weight=0.8,
    ),
)

PROGRAMS_BY_EXEC: Dict[str, ProgramProfile] = {p.exec_name: p for p in BENIGN_PROGRAMS}


class TargetKind(Enum):
    """What an attack step acts on."""

    PROCESS = "process"
    FILE = "file"
    FLOW = "flow"


@dataclass(frozen=True)
class AttackStep:
    """One event of an attack: ``actor`` role performs ``action`` on ``target``.

    For a ``PROCESS`` target, ``target`` names the role of the new process
    (the step is its fork); for ``FILE`` it is a path template; for ``FLOW``
    it names a flow declared in :attr:`AttackTemplate.flows`.
    """

    actor: str
    action: EventType
    kind: TargetKind
    target: str


@dataclass(frozen=True)
class AttackTemplate:
    """A multi-step attack over named process roles.

    ``roles`` maps each role to the executable it runs; ``entry`` is the role
    of the hijacked process, which runs a benign program and performs some of
    that program's normal activity before the attack steps. ``poison_role``
    is the role whose behaviour poisoned training samples imitate.
    """

    name: str
    entry: str
    roles: Dict[str, str]
    flows: Dict[str, Peer]
    steps: Tuple[AttackStep, ...]
    poison_role: str
    binaries: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.entry not in self.roles or self.poison_role not in self.roles:
            raise ValueError(f"{self.name}: entry and poison roles must be declared")
        if self.roles[self.entry] not in PROGRAMS_BY_EXEC:
            raise ValueError(f"{self.name}: entry role must run a benign program")
        for step in self.steps:
            if step.actor not in self.roles:
                raise ValueError(f"{self.name}: unknown actor role {step.actor}")
            if step.kind is TargetKind.PROCESS and step.target not in self.roles:
                raise ValueError(f"{self.name}: unknown target role {step.target}")
            if step.kind is TargetKind.FLOW and step.target not in self.flows:
                raise ValueError(f"{self.name}: unknown flow {step.target}")

    def steps_of(self, role: str) -> Tuple[AttackStep, ...]:
        """Steps performed by ``role``, in order."""
        return tuple(step for step in self.steps if step.actor == role)


def _step(actor: str, action: EventType, kind: TargetKind, target: str) -> AttackStep:
    return AttackStep(actor, action, kind, target)


E, P, F, N = EventType, TargetKind.PROCESS, TargetKind.FILE, TargetKind.FLOW

ATTACK_TEMPLATES: Tuple[AttackTemplate, ...] = (
    AttackTemplate(
        name="webshell_exfil",
        entry="entry",
        roles={"entry": "nginx", "shell": "sh", "implant": "kworkerd"},
        flows={"c2": Peer("203.0.113.66", "4444")},
        binaries={"shell": "/bin/sh", "implant": "/tmp/.cache-{tag}/kworkerd"},
        poison_role="implant",
        steps=(
            _step("entry", E.FORK, P, "shell"),
            _step("shell", E.WRITE, F, "/tmp/.cache-{tag}/kworkerd"),
            _step("shell", E.MODIFY_FILE_ATTRIBUTES, F, "/tmp/.cache-{tag}/kworkerd"),
            _step("shell", E.FORK, P, "implant"),
            _step("implant", E.READ, F, "/etc/shadow"),
            _step("implant", E.READ, F, "/home/user/.ssh/id_rsa"),
            _step("implant", E.CONNECT, N, "c2"),
            _step("implant", E.SENDTO, N, "c2"),
        ),
    ),
    AttackTemplate(
        name="phishing_dropper",
        entry="entry",
        roles={"entry": "thunderbird", "loader": "python3", "beacon": "updater"},
        flows={"stage": Peer("198.51.100.77", "8080"), "c2": Peer("203.0.113.9", "443")},
        binaries={"loader": "/usr/bin/python3", "beacon": "/home/user/.local/bin/updater-{tag}"},
        poison_role="beacon",
        steps=(
            _step("entry", E.WRITE, F, "/home/user/Downloads/invoice-{tag}.py"),
            _step("entry", E.FORK, P, "loader"),
            _step("loader", E.READ, F, "/home/user/Downloads/invoice-{tag}.py"),
            _step("loader", E.CONNECT, N, "stage"),
            _step("loader", E.RECVFROM, N, "stage"),
            _step("loader", E.WRITE, F, "/home/user/.local/bin/updater-{tag}"),
            _step("loader", E.WRITE, F, "/var/spool/cron/user"),
            _step("loader", E.FORK, P, "beacon"),
            _step("beacon", E.CONNECT, N, "c2"),
            _step("beacon", E.SENDTO, N, "c2"),
        ),
    ),
    AttackTemplate(
        name="privesc_tamper",
        entry="entry",
        roles={"entry": "sshd", "shell": "bash", "exploit": "pwnkit-{tag}"},
        flows={"fetch": Peer("198.51.100.23", "80")},
        binaries={"shell": "/bin/bash", "exploit": "/tmp/.x-{tag}/pwnkit-{tag}"},
        poison_role="exploit",
        steps=(
            _step("entry", E.FORK, P, "shell"),
            _step("shell", E.CONNECT, N, "fetch"),
            _step("shell", E.RECVFROM, N, "fetch"),
            _step("shell", E.WRITE, F, "/tmp/.x-{tag}/pwnkit-{tag}"),
            _step("shell", E.FORK, P, "exploit"),
            _step("exploit", E.WRITE, F, "/etc/shadow"),
            _step("exploit", E.WRITE, F, "/etc/sudoers"),
            _step("exploit", E.UNLINK, F, "/var/log/auth.log"),
        ),
    ),
    AttackTemplate(
        name="credential_harvest",
        entry="entry",
        roles={"entry": "python3"},
        flows={"drop": Peer("203.0.113.40", "21")},
        poison_role="entry",
        steps=(
            _step("entry", E.READ, F, "/home/user/.ssh/id_rsa"),
            _step("entry", E.READ, F, "/home/user/.aws/credentials"),
            _step("entry", E.WRITE, F, "/tmp/.{tag}.tgz"),
            _step("entry", E.CONNECT, N, "drop"),
            _step("entry", E.SENDTO, N, "drop"),
            _step("entry", E.UNLINK, F, "/tmp/.{tag}.tgz"),
        ),
    ),
)

TEMPLATES_BY_NAME: Dict[str, AttackTemplate] = {t.name: t for t in ATTACK_TEMPLATES}
