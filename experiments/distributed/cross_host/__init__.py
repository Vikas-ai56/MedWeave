"""T5.5 readiness: the cross-host deployment exercised on one machine.

Four hospital hosts and the witness are directories (`hosts/<id>/`) holding only what that host would
hold, and processes bound to their own loopback addresses (127.0.0.11–15). etcd runs with mutual TLS on
its own PKI; coordinator-to-hospital calls and artifact regions go through the site agents
(`coordinator.agent`), never the T5.3 bridge or a shared directory. See `launcher.py`.
"""
