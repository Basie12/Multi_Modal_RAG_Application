variable "project" {
  description = "Name prefix for every resource."
  type        = string
  default     = "fda-rag"
}

variable "region" {
  description = "AWS region. Bedrock's Claude Sonnet must be available in it."
  type        = string
  default     = "us-east-1"
}

variable "allowed_cidr" {
  description = "Who may open the UI, e.g. \"203.0.113.7/32\" (your IP). Nothing else is reachable from the internet."
  type        = string
}

variable "instance_type" {
  description = "One instance runs the whole stack; the API's reranker needs ~2 GB, the worker ~1.5 GB while parsing."
  type        = string
  default     = "t3.large"
}

variable "github_repo" {
  description = "owner/name of the GitHub repository whose main branch may deploy."
  type        = string
  default     = "Basie12/Multimodel_RAG_Application"
}

variable "create_github_oidc_provider" {
  description = "An AWS account has one GitHub OIDC provider; set true only if it does not exist yet."
  type        = bool
  default     = false
}

variable "bedrock_model_id" {
  description = "Bedrock inference profile for generation."
  type        = string
  default     = "global.anthropic.claude-sonnet-4-6"
}

variable "ui_users" {
  description = "Cognito users to create (username = email). Each gets a temporary password (output) to change at first sign-in."
  type        = list(string)
  default     = []
}

variable "alert_email" {
  description = "Email for the monthly budget alert and the error alarm. Empty = no notifications."
  type        = string
  default     = ""
}

variable "monthly_budget_usd" {
  description = "Budget alert threshold for everything this project creates."
  type        = number
  default     = 15
}
