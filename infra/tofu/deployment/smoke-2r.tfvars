# Stage 1: the two-region data-path smoke (Mumbai owner, Singapore provider). Pass run_id, expires_at,
# owner and alert_email on the command line; nothing account-specific is committed.
stage               = "smoke-2r"
sites               = ["a", "b"]
budget_limit_usd    = 10
max_runtime_minutes = 180 # hosts power off (terminate) 3 h after first boot
