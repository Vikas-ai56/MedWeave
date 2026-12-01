# Stage 1: the two-region data-path smoke (Mumbai owner, Singapore provider). Pass run_id, expires_at,
# owner and alert_email on the command line; nothing account-specific is committed.
stage            = "smoke-2r"
sites            = ["a", "b"]
budget_limit_usd = 10
