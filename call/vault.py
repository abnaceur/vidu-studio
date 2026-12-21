"""Per-agent roles, trusted organizations and encrypted credentials.

Secrets are sealed with AES-GCM under a key file kept beside the database, never in it. They are
decrypted only on the server, for the moment a command runs. Browsers and conversation providers
only ever see a credential's label, type, host and user name.
"""

import ipaddress
import json
import os
import re
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .profiles import Conflict, Invalid

KINDS = {"ssh-key": "SSH key", "ssh-password": "SSH password", "api-token": "API token"}
STALE = "The access settings changed. Reload before saving."
HOST = re.compile(r"(?=.{1,253}$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*")
USER = re.compile(r"[a-z_][a-z0-9_.-]{0,31}")
HEADER = re.compile(r"[A-Za-z0-9-]{1,64}")


def text(data, key, limit, *, required=False):
    value = data.get(key, "")
    if not isinstance(value, str) or len(value) > limit:
        raise Invalid(f"Use at most {limit:,} characters for {key}.")
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", value):
        raise Invalid(f"Remove unsupported characters from {key}.")
    value = value.strip()
    if required and not value:
        raise Invalid(f"Enter the {key}.")
    return value


def host_name(value):
    value = value.strip().lower().strip("[]")
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        pass
    if not HOST.fullmatch(value):
        raise Invalid("Enter a host name or IP address, without a user name or port.")
    return value


def base_url(value):
    try:
        url = urlsplit(value.strip())
        url.port
    except ValueError as error:
        raise Invalid("Check the API address and port.") from error
    if url.scheme not in ("https", "http") or not url.hostname or url.username or url.query or url.fragment:
        raise Invalid("Enter the API base address, such as https://api.example.com/v1.")
    if url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1"):
        try:
            if not ipaddress.ip_address(url.hostname).is_private:
                raise ValueError
        except ValueError as error:
            raise Invalid("Use HTTPS for APIs. HTTP is accepted only for private network addresses.") from error
    return value.strip().rstrip("/")


class Vault:
    def __init__(self, db, key_file=None):
        self.db = db
        self.cipher = AESGCM(self._key(key_file))
        db.executescript("""
            CREATE TABLE IF NOT EXISTS agent_access (
                agent TEXT PRIMARY KEY REFERENCES agents ON DELETE CASCADE,
                roles TEXT NOT NULL DEFAULT '', organizations TEXT NOT NULL DEFAULT '[]',
                version INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS credentials (
                id TEXT PRIMARY KEY, agent TEXT NOT NULL REFERENCES agents ON DELETE CASCADE,
                label TEXT NOT NULL, kind TEXT NOT NULL, host TEXT NOT NULL, port INTEGER,
                username TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '',
                secret BLOB NOT NULL, known_hosts TEXT NOT NULL DEFAULT '',
                UNIQUE(agent, label)
            );
            CREATE TABLE IF NOT EXISTS action_log (
                id INTEGER PRIMARY KEY, at REAL NOT NULL, agent TEXT NOT NULL, caller TEXT NOT NULL,
                credential TEXT NOT NULL, target TEXT NOT NULL, command TEXT NOT NULL,
                mode TEXT NOT NULL, status INTEGER, seconds REAL
            );
            CREATE INDEX IF NOT EXISTS agent_actions ON action_log(agent, at);
        """)

    @staticmethod
    def _key(key_file):
        if key_file is None:
            return AESGCM.generate_key(bit_length=256)
        path = Path(key_file)
        if not path.exists():
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as file:
                file.write(AESGCM.generate_key(bit_length=256))
        key = path.read_bytes()
        if len(key) != 32:
            raise RuntimeError(f"{path} is not a valid credential key. Restore it from backup.")
        return key

    def _seal(self, credential, secret):
        nonce = secrets.token_bytes(12)
        return nonce + self.cipher.encrypt(nonce, secret.encode(), credential.encode())

    def secret(self, agent, credential):
        row = self.db.execute(
            "SELECT secret FROM credentials WHERE agent=? AND id=?", (agent, credential)
        ).fetchone()
        if not row:
            raise Invalid("This credential no longer exists.")
        blob = bytes(row[0])
        return self.cipher.decrypt(blob[:12], blob[12:], credential.encode()).decode()

    # Settings visible to the administrator. Never include a secret.
    def settings(self, agent):
        row = self.db.execute("SELECT * FROM agent_access WHERE agent=?", (agent,)).fetchone()
        return dict(
            roles=row["roles"] if row else "",
            organizations=json.loads(row["organizations"]) if row else [],
            version=row["version"] if row else 0,
            credentials=self.credentials(agent),
            log=self.log(agent),
        )

    def credentials(self, agent):
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT id,label,kind,host,port,username,notes,known_hosts != '' AS pinned"
                " FROM credentials WHERE agent=? ORDER BY label",
                (agent,),
            )
        ]

    def save_settings(self, agent, data, assigned):
        roles = text(data, "roles", 6000)
        organizations = data.get("organizations", [])
        if not isinstance(organizations, list) or not all(isinstance(o, str) for o in organizations):
            raise Invalid("Choose organizations from the list.")
        if not set(organizations) <= set(assigned):
            raise Invalid("Only organizations assigned to this agent can be trusted. Reload the page.")
        version = data.get("version")
        if type(version) is not int or version < 0:
            raise Invalid("Reload this page before saving changes.")
        with self.db:
            if version == 0:
                result = self.db.execute(
                    "INSERT INTO agent_access VALUES (?,?,?,1) ON CONFLICT(agent) DO NOTHING",
                    (agent, roles, json.dumps(sorted(set(organizations)))),
                )
            else:
                result = self.db.execute(
                    "UPDATE agent_access SET roles=?, organizations=?, version=version+1"
                    " WHERE agent=? AND version=?",
                    (roles, json.dumps(sorted(set(organizations))), agent, version),
                )
            if not result.rowcount:
                raise Conflict(STALE)

    def save_credential(self, agent, data, credential=None):
        kind = data.get("kind")
        if kind not in KINDS:
            raise Invalid("Choose a credential type.")
        label = text(data, "label", 60, required=True)
        notes = text(data, "notes", 1000)
        username = text(data, "username", 64)
        if kind == "api-token":
            host, port = base_url(text(data, "host", 300, required=True)), None
            if username and not HEADER.fullmatch(username):
                raise Invalid("Enter a header name such as X-API-Key, or leave it blank for a bearer token.")
        else:
            host = host_name(text(data, "host", 253, required=True))
            port = data.get("port", 22)
            if type(port) is not int or not 1 <= port <= 65535:
                raise Invalid("Enter a port from 1 to 65535.")
            if not USER.fullmatch(username):
                raise Invalid("Enter the server user name, such as ubuntu or deploy.")
        secret = data.get("secret")
        if credential and secret in (None, ""):
            secret = None
        elif not isinstance(secret, str) or not 1 <= len(secret) <= 16000:
            raise Invalid("Enter the secret, up to 16,000 characters.")
        if secret is not None and kind == "ssh-key":
            secret = secret.strip() + "\n"
            if "PRIVATE KEY-----" not in secret:
                raise Invalid("Paste the complete private key, including its BEGIN and END lines.")
            if "ENCRYPTED" in secret:
                raise Invalid("Use a private key without a passphrase.")
        try:
            with self.db:
                if credential:
                    current = self.db.execute(
                        "SELECT host,port FROM credentials WHERE id=? AND agent=?", (credential, agent)
                    ).fetchone()
                    if not current:
                        raise Invalid("This credential no longer exists.")
                    moved = (current["host"], current["port"]) != (host, port)
                    self.db.execute(
                        "UPDATE credentials SET label=?,kind=?,host=?,port=?,username=?,notes=?"
                        + (",known_hosts=''" if moved else "")
                        + " WHERE id=?",
                        (label, kind, host, port, username, notes, credential),
                    )
                    if secret is not None:
                        self.db.execute(
                            "UPDATE credentials SET secret=? WHERE id=?",
                            (self._seal(credential, secret), credential),
                        )
                else:
                    if secret is None:
                        raise Invalid("Enter the secret.")
                    credential = "c" + secrets.token_hex(6)
                    self.db.execute(
                        "INSERT INTO credentials(id,agent,label,kind,host,port,username,notes,secret)"
                        " VALUES (?,?,?,?,?,?,?,?,?)",
                        (credential, agent, label, kind, host, port, username, notes, self._seal(credential, secret)),
                    )
        except Exception as error:
            if "UNIQUE" in str(error):
                raise Conflict("Another credential of this agent already uses this name.") from error
            raise
        return credential

    def remove_credential(self, agent, credential):
        with self.db:
            if not self.db.execute(
                "DELETE FROM credentials WHERE id=? AND agent=?", (credential, agent)
            ).rowcount:
                raise Invalid("This credential no longer exists.")

    def known_hosts(self, credential):
        row = self.db.execute("SELECT known_hosts FROM credentials WHERE id=?", (credential,)).fetchone()
        return row[0] if row else ""

    def pin(self, credential, known):
        """Remember a server's host key on first use. Later connections must present the same key."""
        with self.db:
            self.db.execute(
                "UPDATE credentials SET known_hosts=? WHERE id=? AND known_hosts=''", (known[:20000], credential)
            )

    def trusted(self, agent):
        row = self.db.execute("SELECT organizations FROM agent_access WHERE agent=?", (agent,)).fetchone()
        return set(json.loads(row[0])) if row else set()

    def roles(self, agent):
        row = self.db.execute("SELECT roles FROM agent_access WHERE agent=?", (agent,)).fetchone()
        return row[0] if row else ""

    def record(self, agent, caller, credential, target, command, mode, status=None, seconds=None):
        with self.db:
            self.db.execute(
                "INSERT INTO action_log(at,agent,caller,credential,target,command,mode,status,seconds)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (time.time(), agent, caller, credential, target, command[:2000], mode, status, seconds),
            )
            self.db.execute(
                "DELETE FROM action_log WHERE agent=? AND id NOT IN"
                " (SELECT id FROM action_log WHERE agent=? ORDER BY id DESC LIMIT 500)",
                (agent, agent),
            )

    def log(self, agent, limit=30):
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT at,caller,credential,target,command,mode,status,seconds FROM action_log"
                " WHERE agent=? ORDER BY id DESC LIMIT ?",
                (agent, limit),
            )
        ]
