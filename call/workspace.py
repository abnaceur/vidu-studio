"""Local Agent Studio storage. Provision the single administrator from a terminal."""

import argparse
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from dataclasses import asdict
from pathlib import Path

from . import portraits
from .access import Directory, email_address
from .vault import Vault
from .profiles import SEEDS, Conflict, Invalid, Profile, initial_profiles, provider_id
from .voice import WORK

STALE = "This record changed in another tab. Reload the page to see the latest version."


def password_hash(password, salt):
    return hashlib.scrypt(
        password.encode(), salt=salt, n=2**17, r=8, p=1, maxmem=192 * 1024 * 1024, dklen=64
    )


def verify_password(account, email, password):
    if account is None:
        return False
    expected, salt, digest = account
    actual = password_hash(password, salt)
    return hmac.compare_digest(actual, digest) and hmac.compare_digest(
        email.strip().casefold().encode(), expected.encode()
    )


class Workspace:
    def __init__(self, database=":memory:"):
        self.portraits = None if database == ":memory:" else Path(database).resolve().parent / "portraits"
        self.db = sqlite3.connect(database)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS admin (
                id INTEGER PRIMARY KEY CHECK (id=1), email TEXT NOT NULL, salt BLOB NOT NULL, digest BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS agents (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, avatar TEXT NOT NULL, role TEXT NOT NULL,
                definition TEXT NOT NULL, knowledge TEXT NOT NULL, greeting TEXT NOT NULL,
                provider TEXT NOT NULL, version INTEGER NOT NULL, sources TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS preferences (
                id INTEGER PRIMARY KEY CHECK (id=1), setup TEXT NOT NULL, conversation TEXT NOT NULL,
                version INTEGER NOT NULL
            );
            INSERT OR IGNORE INTO preferences VALUES (1, 'codex', 'codex', 1);
            CREATE TABLE IF NOT EXISTS connections (provider TEXT PRIMARY KEY, enabled INTEGER NOT NULL);
            INSERT OR IGNORE INTO connections VALUES ('codex', 1), ('claude', 0);
        """)
        self.directory = Directory(self.db)
        self.vault = Vault(self.db, None if self.portraits is None else self.portraits.parent / "vault.key")
        with self.db:
            if "sources" not in {row["name"] for row in self.db.execute("PRAGMA table_info(agents)")}:
                self.db.execute("ALTER TABLE agents ADD COLUMN sources TEXT NOT NULL DEFAULT ''")
            for agent in initial_profiles():
                self._insert(agent, seed=True)

    @classmethod
    def local(cls):
        directory = Path(os.environ.get("CALL_STUDIO_DIR", WORK / "studio")).expanduser().resolve()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        file = directory / "workspace.sqlite3"
        file.touch(mode=0o600, exist_ok=True)
        file.chmod(0o600)
        return cls(file)

    def close(self):
        self.db.close()

    def account(self):
        return self.db.execute("SELECT email, salt, digest FROM admin WHERE id=1").fetchone()

    def provision(self, email, password, *, reset=False):
        email = email.strip().casefold()
        if self.account() and not reset:
            raise Invalid("An administrator already exists. Use --reset to replace the login.")
        email = email_address(email)
        if self.directory.account(email):
            raise Invalid("This email address belongs to a platform user.")
        if not 12 <= len(password) <= 256:
            raise Invalid("Use a password of 12 to 256 characters.")
        salt = secrets.token_bytes(32)
        with self.db:
            self.db.execute(
                "INSERT INTO admin VALUES (1, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET email=excluded.email,salt=excluded.salt,digest=excluded.digest",
                (email, salt, password_hash(password, salt)),
            )

    def preferences(self):
        return dict(self.db.execute("SELECT setup, conversation, version FROM preferences").fetchone())

    def set_preferences(self, data):
        setup = provider_id(data.get("setup"))
        conversation = provider_id(data.get("conversation"))
        with self.db:
            result = self.db.execute(
                "UPDATE preferences SET setup=?, conversation=?, version=version+1 WHERE version=?",
                (setup, conversation, self._version(data)),
            )
            if not result.rowcount:
                raise Conflict(STALE)

    def enabled(self, provider):
        return bool(
            self.db.execute("SELECT enabled FROM connections WHERE provider=?", (provider,)).fetchone()[0]
        )

    def connect(self, provider, enabled):
        with self.db:
            self.db.execute(
                "UPDATE connections SET enabled=? WHERE provider=?", (enabled, provider_id(provider))
            )

    def conversation(self, profile):
        if profile.provider == "default":
            return self.preferences()["conversation"]
        return profile.provider

    def profiles(self):
        return [Profile(**row) for row in self.db.execute("SELECT * FROM agents ORDER BY rowid")]

    def profile(self, key):
        row = self.db.execute("SELECT * FROM agents WHERE id=?", (key,)).fetchone()
        return Profile(**row) if row else None

    @staticmethod
    def _version(data):
        value = data.get("version")
        if type(value) is not int or not 0 < value < 2**63:
            raise Invalid("Reload this page before saving changes.")
        return value

    def _insert(self, agent, *, seed=False):
        self.db.execute(
            "INSERT INTO agents (id, name, avatar, role, definition, knowledge, greeting, provider, version, sources) "
            "VALUES (:id, :name, :avatar, :role, :definition, :knowledge, :greeting, :provider, :version, :sources)"
            + (" ON CONFLICT(id) DO NOTHING" if seed else ""),
            asdict(agent),
        )

    def save(self, data, key=None):
        version = self._version(data) + 1 if key else 1
        saved = self.profile(key) if key else None
        if saved and "sources" not in data:
            data = {**data, "sources": saved.sources}
        profile = Profile.read(
            data, key or secrets.token_hex(10), version, portrait=bool(saved and saved.avatar == "portrait")
        )
        if key in SEEDS and profile.avatar != key.removeprefix("sami-"):
            raise Invalid("The two original agents keep their own camera view.")
        with self.db:
            if key is None:
                self._insert(profile)
            else:
                result = self.db.execute(
                    "UPDATE agents SET name=:name, avatar=:avatar, role=:role, definition=:definition,"
                    " knowledge=:knowledge, greeting=:greeting, provider=:provider, version=:version, sources=:sources"
                    " WHERE id=:id AND version=:version-1",
                    asdict(profile),
                )
                if not result.rowcount:
                    raise Conflict(STALE)
        return profile

    def install_portrait(self, key, data):
        """Link a finished local 3D performance once. Never replace edits on startup."""
        directory = portraits.folder(self.portraits, key)
        if self.profile(key):
            raise Conflict("This agent already exists. Edit the profile in Agent Studio.")
        if not isinstance(data, dict):
            raise Invalid("The profile must be a JSON object.")
        profile = Profile.read({**data, "avatar": "portrait"}, key, portrait=True)
        portraits.verify_bundle(directory)
        with self.db:
            self._insert(profile)
        return profile

    def delete(self, key, data):
        if key in SEEDS:
            raise Invalid("The two original agents can be edited but cannot be deleted.")
        with self.db:
            result = self.db.execute(
                "DELETE FROM agents WHERE id=? AND version=?", (key, self._version(data))
            )
            if not result.rowcount:
                raise Conflict(STALE)


def main():
    parser = argparse.ArgumentParser(description="Set the administrator for this local Agent Studio.")
    parser.add_argument("--reset", action="store_true", help="Replace the existing administrator login.")
    parser.add_argument(
        "--portrait",
        nargs=2,
        metavar=("ID", "PROFILE"),
        help="Register a local portrait and its profile JSON.",
    )
    args = parser.parse_args()
    workspace = Workspace.local()
    try:
        if args.portrait:
            if args.reset or not workspace.account():
                parser.error("Set up your administrator separately before importing a portrait.")
            key, filename = args.portrait
            try:
                data = json.loads(Path(filename).read_text(encoding="utf-8"))
            except (ValueError, OSError):
                parser.error("Use a valid local profile JSON file.")
            workspace.install_portrait(key, data)
            print("Portrait added. Open /admin to edit the agent or start a call.")
            return
        if workspace.account() and not args.reset:
            parser.error("An administrator already exists. Use --reset to replace the login.")
        email = input("Admin email: ")
        password = getpass.getpass("Admin password: ")
        if password != getpass.getpass("Repeat password: "):
            parser.error("Passwords did not match.")
        workspace.provision(email, password, reset=args.reset)
        print("Administrator saved. Open /admin on your local call server.")
    except Invalid as error:
        parser.error(str(error))
    finally:
        workspace.close()


if __name__ == "__main__":
    main()
