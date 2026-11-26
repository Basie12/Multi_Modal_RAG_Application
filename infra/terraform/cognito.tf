# Users sign in to the UI; the API verifies their ID token (src/api/deps.py)
# and acts as the tenant in custom:tenant_id. Free at this scale.

resource "aws_cognito_user_pool" "users" {
  name                     = "${local.name}-users"
  username_attributes      = ["email"]
  auto_verified_attributes = ["email"]
  deletion_protection      = "INACTIVE"

  admin_create_user_config {
    allow_admin_create_user_only = true # no self sign-up on a demo
  }

  password_policy {
    minimum_length                   = 12
    require_lowercase                = true
    require_uppercase                = true
    require_numbers                  = true
    require_symbols                  = false
    temporary_password_validity_days = 7
  }

  schema {
    name                     = "tenant_id"
    attribute_data_type      = "String"
    mutable                  = true
    developer_only_attribute = false
    string_attribute_constraints {
      min_length = 1
      max_length = 64
    }
  }
}

resource "aws_cognito_user_pool_client" "ui" {
  name         = "${local.name}-ui"
  user_pool_id = aws_cognito_user_pool.users.id

  generate_secret     = false # a public client: the UI signs in with username and password
  explicit_auth_flows = ["ALLOW_USER_PASSWORD_AUTH", "ALLOW_REFRESH_TOKEN_AUTH"]
  read_attributes     = ["email", "custom:tenant_id"]
  write_attributes    = ["email"] # users cannot change their own tenant

  id_token_validity      = 60
  access_token_validity  = 60
  refresh_token_validity = 7
  token_validity_units {
    id_token      = "minutes"
    access_token  = "minutes"
    refresh_token = "days"
  }
  prevent_user_existence_errors = "ENABLED"
}

resource "random_password" "ui_user" {
  for_each    = toset(var.ui_users)
  length      = 16
  min_upper   = 1
  min_lower   = 1
  min_numeric = 1
  special     = false
}

resource "aws_cognito_user" "ui" {
  for_each           = toset(var.ui_users)
  user_pool_id       = aws_cognito_user_pool.users.id
  username           = each.value
  temporary_password = random_password.ui_user[each.value].result
  message_action     = "SUPPRESS" # no invitation email; the password is a Terraform output
  attributes = {
    email          = each.value
    email_verified = "true"
    tenant_id      = "t_default" # the provider adds the "custom:" prefix
  }
}
