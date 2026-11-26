# One EC2 instance in the default VPC runs the docker compose stack (qdrant,
# redis, api, worker, ui) from ECR images. No load balancer, NAT gateway or
# managed services: the cheapest shape that still exercises the whole
# lifecycle. Only the UI port is open, and only to var.allowed_cidr; deploys
# and admin go through SSM, so there is no SSH.

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
  filter {
    name   = "default-for-az"
    values = ["true"]
  }
}

data "aws_ssm_parameter" "al2023" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

data "aws_caller_identity" "current" {}

resource "random_id" "suffix" {
  byte_length = 3
}

locals {
  name   = var.project
  suffix = random_id.suffix.hex
}

resource "aws_security_group" "app" {
  name        = "${local.name}-app"
  description = "UI from the allowed CIDR only"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "Streamlit UI"
    from_port   = 8501
    to_port     = 8501
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }

  egress {
    description = "ECR, S3, Bedrock, Cognito, SSM"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "app" {
  ami                    = data.aws_ssm_parameter.al2023.value
  instance_type          = var.instance_type
  subnet_id              = data.aws_subnets.default.ids[0]
  vpc_security_group_ids = [aws_security_group.app.id]
  iam_instance_profile   = aws_iam_instance_profile.app.name

  metadata_options {
    http_tokens                 = "required" # IMDSv2 only
    http_put_response_hop_limit = 2          # containers reach the instance role
  }

  root_block_device {
    volume_size           = 40 # images (~6 GB), Qdrant data, parse scratch
    volume_type           = "gp3"
    encrypted             = true
    delete_on_termination = true
  }

  user_data = templatefile("${path.module}/user_data.sh.tftpl", {
    region        = var.region
    account_id    = data.aws_caller_identity.current.account_id
    project       = local.name
    bucket        = aws_s3_bucket.documents.bucket
    log_group     = aws_cloudwatch_log_group.app.name
    user_pool_id  = aws_cognito_user_pool.users.id
    app_client_id = aws_cognito_user_pool_client.ui.id
    bedrock_model = var.bedrock_model_id
    compose_file  = file("${path.module}/../../docker/docker-compose.aws.yml")
  })
  user_data_replace_on_change = true

  tags = { Name = "${local.name}-app" }
}
