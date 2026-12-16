"""The cross-host path (T5.5 readiness): each hospital's site agent and the coordinator that calls it.

`service` serves one hospital over mutual TLS; `client` calls it (`RemoteSite`, `RemoteRegionStore`);
`site_main` runs a hospital host and `coordinator_main` the coordinator on the leader's host, from the
records in `deployment`. See docs/distributed/aws-readiness.md.
"""
