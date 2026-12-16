"""Run the MedWeave Control Plane FastAPI + WebSocket server."""

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="MedWeave 4-Country Live Control Plane")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()
    uvicorn.run("control_plane.app:app", host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
