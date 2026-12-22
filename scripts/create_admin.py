"""Create the administrator account, or change its password. Usage: python scripts/create_admin.py"""
import getpass
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub.api import security
from researchhub.api.database import Database


def set_admin(db: Database, username: str, password: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}", username):
        raise ValueError("The username needs 3 to 30 letters, numbers, dots, dashes or underscores.")
    if not 8 <= len(password) <= 128:
        raise ValueError("The password needs 8 to 128 characters.")
    with db.app() as c:
        row = c.execute("SELECT id, is_admin FROM users WHERE username = ?", (username,)).fetchone()
        if row and not row["is_admin"]:
            raise ValueError("This username belongs to a reader. Choose another one.")
        if row:
            c.execute("UPDATE users SET password_hash = ? WHERE id = ?", (security.hash_password(password), row["id"]))
            c.execute("DELETE FROM sessions WHERE user_id = ?", (row["id"],))
            return "Password changed."
        c.execute("INSERT INTO users(username, display_name, password_hash, is_admin, onboarded) VALUES (?, 'Administrator', ?, 1, 1)",
                  (username, security.hash_password(password)))
        return "Administrator created. Log in on the website with this username and password."


if __name__ == "__main__":
    name = input("Admin username: ").strip()
    secret = getpass.getpass("Password (at least 8 characters, not shown while you type): ")
    if secret != getpass.getpass("Same password again: "):
        sys.exit("The two passwords are different. Nothing was changed.")
    try:
        print(set_admin(Database(), name, secret))
    except ValueError as e:
        sys.exit(str(e))
