"""Serve the control plane dashboard behind the login gate:  python -m console.dashboard

Settings come from MEDWEAVE_CONSOLE_PASSWORD_HASH and MEDWEAVE_CONSOLE_SESSION_SECRET (see
`python -m console.passwd`); MEDWEAVE_CONSOLE_PORT (default 8095) and MEDWEAVE_CONSOLE_LISTEN are optional.
"""

import uvicorn

from console.config import GateConfig
from console.gate import Gate


def main() -> None:
    from control_plane.app import (
        app,  # imported late: it reads the host layout and builds AWS clients' settings
    )

    config = GateConfig.from_env()
    uvicorn.run(Gate(app, config), host=config.listen, port=config.port, log_level="info")


if __name__ == "__main__":
    main()
