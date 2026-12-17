"""The console's settings, read from the environment (a systemd `EnvironmentFile` on the host).

Secrets never live in the repository: the password hash and the session secret come from the environment.
`python -m console.passwd` prints a password hash for it.
"""

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PREFIX = "MEDWEAVE_CONSOLE_"
DEFAULT_PORT = 8090
SESSION_SECONDS = 8 * 3600


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ConsoleConfig:
    deployment: Path
    host: Path
    state: Path
    password_hash: str
    session_secret: bytes
    python: str = sys.executable
    listen: str = "0.0.0.0"
    port: int = DEFAULT_PORT
    session_seconds: int = SESSION_SECONDS

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "ConsoleConfig":
        def need(name: str) -> str:
            value = env.get(PREFIX + name)
            if not value:
                raise ConfigError(f"{PREFIX}{name} is not set")
            return value

        secret = bytes.fromhex(need("SESSION_SECRET"))
        if len(secret) < 32:
            raise ConfigError(f"{PREFIX}SESSION_SECRET must be at least 32 bytes (64 hex digits)")
        return cls(
            deployment=Path(need("DEPLOYMENT")), host=Path(need("HOST")), state=Path(need("STATE")),
            password_hash=need("PASSWORD_HASH"), session_secret=secret,
            python=env.get(PREFIX + "PYTHON", sys.executable), listen=env.get(PREFIX + "LISTEN", "0.0.0.0"),
            port=int(env.get(PREFIX + "PORT", DEFAULT_PORT)),
        )  # fmt: skip


@dataclass(frozen=True)
class GateConfig:
    """What the login gate in front of the dashboard needs: no deployment files, only who may sign in."""

    password_hash: str
    session_secret: bytes
    listen: str = "0.0.0.0"
    port: int = 8095
    session_seconds: int = SESSION_SECONDS

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "GateConfig":
        def need(name: str) -> str:
            value = env.get(PREFIX + name)
            if not value:
                raise ConfigError(f"{PREFIX}{name} is not set")
            return value

        secret = bytes.fromhex(need("SESSION_SECRET"))
        if len(secret) < 32:
            raise ConfigError(f"{PREFIX}SESSION_SECRET must be at least 32 bytes (64 hex digits)")
        return cls(password_hash=need("PASSWORD_HASH"), session_secret=secret, listen=env.get(PREFIX + "LISTEN", "0.0.0.0"),
                   port=int(env.get(PREFIX + "PORT", 8095)))  # fmt: skip
