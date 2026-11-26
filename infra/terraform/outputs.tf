output "ui_url" {
  description = "Open this after the first deploy (the instance's public IP changes if it is stopped and started)."
  value       = "http://${aws_instance.app.public_ip}:8501"
}

output "instance_id" {
  value = aws_instance.app.id
}

output "ecr_registry" {
  value = split("/", aws_ecr_repository.app["api"].repository_url)[0]
}

output "ecr_repositories" {
  value = { for k, r in aws_ecr_repository.app : k => r.repository_url }
}

output "documents_bucket" {
  value = aws_s3_bucket.documents.bucket
}

output "cognito_user_pool_id" {
  value = aws_cognito_user_pool.users.id
}

output "cognito_app_client_id" {
  value = aws_cognito_user_pool_client.ui.id
}

output "github_deploy_role_arn" {
  description = "Set as the AWS_DEPLOY_ROLE_ARN repository variable (see README)."
  value       = aws_iam_role.github_deploy.arn
}

output "ui_user_temporary_passwords" {
  description = "terraform output -json ui_user_temporary_passwords; each user replaces it at first sign-in."
  value       = { for u, p in random_password.ui_user : u => p.result }
  sensitive   = true
}
