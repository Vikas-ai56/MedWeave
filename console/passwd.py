"""Print a password hash and a fresh session secret for the console's environment file.

    python -m console.passwd

The password is read without echo; neither it nor the output is stored anywhere by this tool.
"""

import getpass
import secrets
import sys

from console.auth import hash_password


def main() -> int:
    password = getpass.getpass("Console password: ")
    if len(password) < 12:
        print("use at least 12 characters", file=sys.stderr)
        return 1
    if password != getpass.getpass("Again: "):
        print("the two entries differ", file=sys.stderr)
        return 1
    print(f"MEDWEAVE_CONSOLE_PASSWORD_HASH={hash_password(password)}")
    print(f"MEDWEAVE_CONSOLE_SESSION_SECRET={secrets.token_hex(32)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
