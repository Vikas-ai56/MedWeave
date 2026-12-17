"""Run the console on a hospital host:  python -m console   (settings come from MEDWEAVE_CONSOLE_*)."""

from pathlib import Path

import uvicorn

from console.app import create_app
from console.config import ConsoleConfig
from console.fleet import Connection
from console.runs import RunLauncher, coordinator_command, leader_mismatch
from coordinator.agent.deployment import Deployment, Host

REPO = Path(__file__).resolve().parents[1]


def build() -> tuple[ConsoleConfig, object]:
    config = ConsoleConfig.from_env()
    deployment, host = Deployment.read(config.deployment), Host.read(config.host)
    connection = Connection(deployment, host)
    launcher = RunLauncher(config.state, lambda report: coordinator_command(config.python, config.deployment, config.host, report), cwd=REPO,
                           unavailable=leader_mismatch(deployment.leader, host.site))  # fmt: skip
    return config, create_app(config, connection.read, launcher)


def main() -> None:
    config, app = build()
    uvicorn.run(app, host=config.listen, port=config.port, log_level="info")


if __name__ == "__main__":
    main()
