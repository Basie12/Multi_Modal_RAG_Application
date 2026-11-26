# AWS deployment (demo)

One EC2 instance runs the whole stack (Qdrant, Redis, API with the reranker,
worker, Streamlit UI) from images in ECR. It is the cheapest shape that still
runs the full lifecycle — CI with an eval gate, image builds, deploys, sign-in,
logs and alarms — and `terraform destroy` removes all of it.

| Resource | Why |
|---|---|
| EC2 `t3.large` (8 GB), default VPC, 40 GB encrypted disk | The stack; the reranker needs ~2 GB, a parse ~1.5 GB |
| Security group | Only the UI port (8501), only from `allowed_cidr`; no SSH |
| ECR repositories `api`, `worker`, `ui` | Images built by GitHub Actions; the last 3 of each kept |
| S3 bucket (private, encrypted) | The label PDFs (`corpus/`) |
| Cognito user pool + public app client | UI sign-in; the API verifies the ID token and reads `custom:tenant_id` |
| IAM instance role | ECR pull, the bucket, Bedrock (Claude Sonnet), CloudWatch logs, SSM; no keys on the instance |
| IAM role for GitHub Actions (OIDC) | Push images, upload the corpus, run deploy commands; only `main` of this repo |
| CloudWatch log group (7 days), 2 alarms, budget | Container logs, application errors, instance health, a monthly cost alert |

## Cost

| Item | Cost |
|---|---|
| EC2 `t3.large` | ~$0.08 per hour while running (~$2 a day) |
| Disk, ECR images, logs | ~$4 a month |
| Bedrock (Claude Sonnet) | ~$0.01 per question |
| Cognito, S3, alarms | free at this scale |

Stop the instance when you are not demoing (`aws ec2 stop-instances
--instance-ids $(terraform output -raw instance_id)`); only the disk and images
are billed while it is stopped. `terraform destroy` removes everything.

## Steps

1. **Configure.** In `infra/terraform/`:

   ```bash
   cp terraform.tfvars.example terraform.tfvars   # your IP, UI users, alert email
   terraform init
   terraform apply
   ```

   `apply` creates 25 resources. With `alert_email` set, confirm the SNS
   subscription email AWS sends.

2. **Let GitHub deploy.** Give the Deploy workflow the two outputs it needs
   (repository variables; an ARN and a bucket name are not secrets):

   ```bash
   gh variable set AWS_DEPLOY_ROLE_ARN --body "$(terraform output -raw github_deploy_role_arn)"
   gh variable set DOCUMENTS_BUCKET --body "$(terraform output -raw documents_bucket)"
   ```

   Until `AWS_DEPLOY_ROLE_ARN` is set, the Deploy workflow skips itself.

3. **Deploy.** Run the **Deploy** workflow (Actions → Deploy → Run workflow), or
   merge to `main`. It builds the three images, pushes them to ECR, uploads the
   label PDFs, restarts the stack on the instance, indexes the labels and checks
   that the API is ready with its real models.

4. **Sign in.** Open `terraform output -raw ui_url`. Each user in `ui_users`
   signs in with the temporary password from
   `terraform output -json ui_user_temporary_passwords` and sets their own.

5. **Tear down.**

   ```bash
   terraform destroy
   ```

## Notes

- **The UI is plain HTTP** on the instance's public IP, reachable only from
  `allowed_cidr`. HTTPS needs a domain and a certificate (and usually a load
  balancer), which this demo leaves out. If your IP changes, update
  `allowed_cidr` and `terraform apply`.
- **The public IP changes** when the instance is stopped and started; read it
  again with `terraform refresh && terraform output -raw ui_url`.
- **Reranking runs on CPU** (~9 s per question with the default 20
  candidates); there is no GPU.
- **On the instance**, `/opt/rag` holds the compose file, its `.env` and
  `deploy.sh`, `ingest.sh` and `smoke.sh`, which the Deploy workflow runs over
  SSM. For a shell: `aws ssm start-session --target $(terraform output -raw instance_id)`.
- **State** is local (`terraform.tfstate`, git-ignored). Keep it until you
  `destroy`.
