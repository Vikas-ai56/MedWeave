"""The four-region AWS run (G3, T5.5): the operator's steps (`ops`) and the steps each host runs (`host`).

The OpenTofu stage `full-4r` provisions four hospital hosts and the witness. `ops` prepares what each host
receives, copies it through the host's own private bucket, and drives every host step through SSM, so each
command is in the SSM history. Private state never leaves a hospital host: the same-work comparison of
private state and the held-out evaluation run on the hospital's own host, and only fingerprints, metrics
and Backbone updates (the shared kind of data) come back.
"""
