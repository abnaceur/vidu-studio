"""Organization membership and per-agent web publications, stored alongside profiles."""

import re
import secrets
import sqlite3
from urllib.parse import urlsplit

from .profiles import Conflict, Invalid


def origin(value, *, public=False):
    if not isinstance(value, str) or not value.isascii() or len(value) > 300:
        raise Invalid("Enter a website origin such as https://example.com.")
    try:
        url = urlsplit(value.strip())
        host, port = url.hostname or "", url.port
    except ValueError as exc:
        raise Invalid("Check the website address and port.") from exc
    secure = url.scheme == "https"
    if not secure and (public or host not in ("localhost", "127.0.0.1") or url.scheme != "http"):
        raise Invalid("Use HTTPS for websites. HTTP is available for local tests.")
    if (
        url.path not in ("", "/")
        or url.query
        or url.fragment
        or url.username is not None
        or port == 0
        or len(host) > 253
        or not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in host.split("."))
    ):
        raise Invalid("Enter only the website origin, without a path, credentials or wildcard.")
    suffix = "" if port in (None, 443 if secure else 80) else f":{port}"
    return f"{url.scheme}://{host}{suffix}"


def email_address(value):
    email = value.strip().casefold() if isinstance(value, str) else ""
    if len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise Invalid("Enter a valid email address.")
    return email


class Directory:
    def __init__(self, db):
        self.db = db
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS organizations (
                id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, version INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS assignments (
                org TEXT REFERENCES organizations ON DELETE CASCADE,
                agent TEXT REFERENCES agents ON DELETE CASCADE,
                PRIMARY KEY(org, agent)
            );
            CREATE TABLE IF NOT EXISTS platform_users (
                id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, salt BLOB NOT NULL, digest BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memberships (
                org TEXT NOT NULL REFERENCES organizations ON DELETE CASCADE,
                user_id TEXT REFERENCES platform_users ON DELETE CASCADE,
                admin_id INTEGER REFERENCES admin ON DELETE CASCADE,
                CHECK ((user_id IS NULL) != (admin_id IS NULL)),
                UNIQUE (org, user_id), UNIQUE (org, admin_id)
            );
            CREATE INDEX IF NOT EXISTS member_organizations ON memberships(user_id,org);
            CREATE TABLE IF NOT EXISTS publications (
                agent TEXT PRIMARY KEY REFERENCES agents ON DELETE CASCADE,
                token TEXT UNIQUE NOT NULL, origins TEXT NOT NULL
            );
        """)

        # Migrate the original one-login-per-organization schema in one transaction.
        with db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='members'").fetchone():
                db.execute("INSERT INTO platform_users SELECT id,email,salt,digest FROM members")
                db.execute("INSERT INTO memberships(org,user_id) SELECT org,id FROM members")
                db.execute("DROP TABLE members")

    def account(self, email):
        return self.db.execute(
            "SELECT email,salt,digest,id FROM platform_users WHERE email=?", (email.strip().casefold(),)
        ).fetchone()

    def member(self, email):
        """Unassigned accounts remain available in the picker, without sign-in access."""
        account = self.account(email)
        if (
            account
            and self.db.execute("SELECT 1 FROM memberships WHERE user_id=?", (account["id"],)).fetchone()
        ):
            return account
        return None

    def users(self):
        return [
            dict(r)
            for r in self.db.execute("""
            SELECT id,email,'member' AS role FROM platform_users
            UNION ALL SELECT 'admin',email,'admin' FROM admin ORDER BY email
        """)
        ]

    def assigned(self, user_id, agent):
        return bool(
            self.db.execute(
                """
            SELECT 1 FROM memberships JOIN assignments USING(org)
            WHERE user_id=? AND agent=?
        """,
                (user_id, agent),
            ).fetchone()
        )

    def teams(self, user_id):
        teams = {}
        for org, name, agent in self.db.execute(
            """
            SELECT o.id,o.name,a.agent FROM memberships m JOIN organizations o ON o.id=m.org
            LEFT JOIN assignments a ON a.org=o.id WHERE m.user_id=? ORDER BY o.name
        """,
            (user_id,),
        ):
            team = teams.setdefault(org, dict(id=org, name=name, agents=[]))
            if agent:
                team["agents"].append(agent)
        return list(teams.values())

    def team(self, key):
        """One organization in the shape teams() gives a member."""
        row = self.organization(key)
        agents = [r[0] for r in self.db.execute("SELECT agent FROM assignments WHERE org=?", (key,))]
        return dict(id=row["id"], name=row["name"], agents=agents)

    def organizations(self):
        entries = {
            r["id"]: dict(r, agents=[], users=[])
            for r in self.db.execute("SELECT * FROM organizations ORDER BY name")
        }
        for org, agent in self.db.execute("SELECT org,agent FROM assignments"):
            entries[org]["agents"].append(agent)
        for user, org, email in self.db.execute("""
            SELECT u.id, m.org, u.email FROM memberships m JOIN platform_users u ON u.id=m.user_id
            UNION ALL
            SELECT 'admin',m.org,a.email FROM memberships m JOIN admin a ON a.id=m.admin_id
            ORDER BY email
        """):
            entries[org]["users"].append(
                dict(id=user, email=email, role="admin" if user == "admin" else "member")
            )
        return list(entries.values())

    def organization(self, key):
        row = self.db.execute("SELECT * FROM organizations WHERE id=?", (key,)).fetchone()
        if not row:
            raise Invalid("This organization no longer exists.")
        return row

    def save(self, data, key=None):
        name = data.get("name")
        agents = data.get("agents", [])
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 90:
            raise Invalid("Enter an organization name up to 90 characters.")
        if not isinstance(agents, list) or not all(isinstance(a, str) for a in agents):
            raise Invalid("Choose agents from the list.")
        if not set(agents) <= {row[0] for row in self.db.execute("SELECT id FROM agents")}:
            raise Invalid("An agent is unavailable. Reload the list.")
        try:
            with self.db:
                if key:
                    if not self.db.execute(
                        "UPDATE organizations SET name=?, version=version+1 WHERE id=? AND version=?",
                        (
                            name.strip(),
                            key,
                            data.get("version") if type(data.get("version")) is int else None,
                        ),
                    ).rowcount:
                        raise Conflict("The organization changed. Reload before saving.")
                    self.db.execute("DELETE FROM assignments WHERE org=?", (key,))
                else:
                    key = secrets.token_hex(10)
                    self.db.execute("INSERT INTO organizations VALUES (?,?,1)", (key, name.strip()))
                self.db.executemany("INSERT INTO assignments VALUES (?,?)", [(key, a) for a in set(agents)])
        except sqlite3.IntegrityError as exc:
            raise Conflict("An organization already uses this name.") from exc
        return key

    def remove(self, key, version):
        with self.db:
            if not self.db.execute(
                "DELETE FROM organizations WHERE id=? AND version=?", (key, version)
            ).rowcount:
                raise Conflict("The organization changed. Reload before removing it.")

    def save_user(self, org, user, email, salt, digest):
        self.organization(org)
        try:
            with self.db:
                if user:
                    if not self.db.execute(
                        """UPDATE platform_users SET salt=?,digest=? WHERE id=?
                           AND EXISTS (SELECT 1 FROM memberships WHERE org=? AND user_id=platform_users.id)""",
                        (salt, digest, user, org),
                    ).rowcount:
                        raise Invalid("Select a member of this organization to reset their password.")
                else:
                    if self.db.execute("SELECT 1 FROM admin WHERE email=?", (email,)).fetchone():
                        raise Conflict("This email already has an account. Choose Existing user.")
                    key = secrets.token_hex(10)
                    self.db.execute(
                        "INSERT INTO platform_users VALUES (?,?,?,?)", (key, email, salt, digest)
                    )
                    self.db.execute("INSERT INTO memberships(org,user_id) VALUES (?,?)", (org, key))
        except sqlite3.IntegrityError as exc:
            raise Conflict("This email already has an account. Choose Existing user.") from exc

    def assign_user(self, org, user):
        self.organization(org)
        if not isinstance(user, str) or not user:
            raise Invalid("Select an existing user.")
        try:
            with self.db:
                if user == "admin":
                    result = self.db.execute(
                        "INSERT INTO memberships(org,admin_id) SELECT ?,id FROM admin", (org,)
                    )
                else:
                    result = self.db.execute(
                        "INSERT INTO memberships(org,user_id) SELECT ?,id FROM platform_users WHERE id=?",
                        (org, user),
                    )
                if not result.rowcount:
                    raise Invalid("This account is unavailable. Choose a user from the list.")
        except sqlite3.IntegrityError as exc:
            raise Conflict("This user already belongs to the organization.") from exc

    def remove_user(self, org, user):
        with self.db:
            if not self.db.execute(
                "DELETE FROM memberships WHERE org=? AND (user_id=? OR (admin_id=1 AND ?='admin'))",
                (org, user, user),
            ).rowcount:
                raise Invalid("This member no longer exists.")

    def publications(self):
        return {
            agent: dict(token=token, origins=origins.splitlines())
            for agent, token, origins in self.db.execute("SELECT * FROM publications")
        }

    def published(self, token):
        return self.db.execute("SELECT * FROM publications WHERE token=?", (token,)).fetchone()

    def publish(self, agent, data):
        if type(data.get("enabled")) is not bool:
            raise Invalid("Choose whether to publish the agent.")
        with self.db:
            current = self.db.execute("SELECT token FROM publications WHERE agent=?", (agent,)).fetchone()
            if (current[0] if current else None) != data.get("token"):
                raise Conflict("The website settings changed. Reload before saving.")
            if not data["enabled"]:
                self.db.execute("DELETE FROM publications WHERE agent=?", (agent,))
                return
            urls = data.get("origins")
            if not isinstance(urls, list) or not 1 <= len(urls) <= 50:
                raise Invalid("Add one to 50 website origins.")
            sites = sorted({origin(url) for url in urls})
            token = current[0] if current and data.get("rotate") is not True else secrets.token_urlsafe(24)
            self.db.execute(
                "INSERT OR REPLACE INTO publications VALUES (?,?,?)", (agent, token, "\n".join(sites))
            )
