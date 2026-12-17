output "console_url" {
  description = "open this in the browser (self-signed certificate: accept the warning once, or pin the fingerprint)"
  value       = "https://${aws_lb.console.dns_name}"
}

output "load_balancer_arn" {
  value = aws_lb.console.arn
}
