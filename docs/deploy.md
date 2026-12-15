# Deploying on AWS

This guide creates the whole system for a demo and deletes it afterwards. It assumes
you have never used AWS. Plan one hour the first time, mostly waiting.

Terraform reads the files in `infra/` and creates everything they describe. One command
creates the system and one command deletes it.

## What you will pay

List prices for Paris (`eu-west-3`), before tax, read on 13 December 2026 from the
[public AWS price files](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/index.json).
A month is 730 hours.

| Part | Price | Per month, always on |
|---|---|---|
| Fargate, the API: 0.5 vCPU and 1 GB, ARM | $0.0237 per hour | $17.29 |
| Load balancer | $0.02646 per hour | $19.32 |
| Public IPv4 address of the API task | $0.005 per hour | $3.65 |
| Secrets Manager, one secret | $0.40 per month | $0.40 |
| **Total** | **about $1.33 per day** | **about $41** |
| With your own domain: two more public addresses | $0.01 per hour | +$7.30, so about $48 |

- French VAT (20%) comes on top: about $49, or $58 with a domain.
- The often quoted $37 is Fargate plus the load balancer, without addresses or the secret.
- These depend on use and stay under a dollar for a demo: load balancer traffic
  ($0.0084 per capacity unit and hour), stored images ($0.10 per GB and month), S3
  ($0.024 per GB and month), DynamoDB, and logs.
- Each indexer task costs about $0.03 per hour while it runs, usually a few minutes.
- CloudFront costs nothing at this size: 1 TB and 10 million requests are free each month.
- The LLM, Weaviate and Langfuse are separate accounts with their own prices. arXiv and
  OpenAlex are free; OpenAlex limits how much you use each day.
- The paper tools run as an MCP server, a subprocess inside the API container. They add
  no AWS service and no cost.

A new AWS account receives $100 in credits, which would cover this. Deleting the system
after the demo is still the best way to save money.

## Why it is built this way

**No NAT gateway.** Tasks need the internet to call arXiv, OpenAlex and the LLM. The classic design
hides them in a private network behind a NAT gateway, for about $36 more per month. Here
they have a public address, but their firewall (security group) accepts connections only
from the load balancer, and the indexer accepts none. The weak point: that firewall is
the only barrier, so a wrong rule would expose the API. In a company, pay for the NAT.

**HTTPS without a domain.** A certificate needs a domain name. Without one, CloudFront
provides an address such as `https://d123.cloudfront.net` with its own certificate. The
load balancer then has no public address: CloudFront reaches it over the private AWS
network ("VPC origin"). Your token is encrypted from the browser to CloudFront. From there
to the API it travels as HTTP inside the AWS network, never over the public internet. AWS
says it encrypts traffic between its sites at the physical layer, but this is not HTTPS
from end to end.

With a domain, users reach the load balancer directly with HTTPS. Behind it, the last hop
to the API is HTTP inside our own network, as in most AWS systems.

Two other options were rejected. A public load balancer behind CloudFront would send the
token over HTTP between two public addresses. ECS Express Mode gives a free HTTPS address,
but AWS creates the load balancer itself, so Terraform could not guarantee its deletion.

**Long answers.** CloudFront closes a connection after 60 seconds of silence and the load
balancer after 120. The API sends a heartbeat every 15 seconds, so streams stay open.

**One API task.** Each API process remembers its own runs, so there is never more than
one. A release stops the old version before it starts the new one: the API is away for a
minute or two and a research run in progress is lost. Do not release during a demo.

## 1. Prepare

Create these accounts:

1. **AWS.** Turn on two-step login (MFA) for the main account. Choose the paid plan if the
   free plan refuses a service; the credits stay valid. In *Billing > Billing preferences*,
   turn on the AWS Free Tier alerts: they continue to work after a destroy, while the
   budget below is deleted with the rest.
2. **Weaviate Cloud.** Create a database. Note its HTTPS address and API key. Check on
   their site how long a free one is kept.
3. **Albert API** or another compatible LLM service, for the LLM key.
4. Optional: **Langfuse** (traces).
5. Optional: an **OpenAlex** key (search and citation counts), free at
   [openalex.org/settings/api](https://openalex.org/settings/api). Without a key the agent
   shares a small daily budget with every other user without a key. The Terraform files
   do not accept `OPENALEX_API_KEY` in `optional_secrets` yet, so on AWS the agent runs
   without a key for now.

Install [Terraform](https://developer.hashicorp.com/terraform/install) 1.11 or later, the
[AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
2.32 or later, and `jq`.

Sign in from the terminal. The first command opens the browser:

```bash
aws login
aws sts get-caller-identity
```

The second one must show your account number. If Terraform later says that it finds no
credentials, add this to `~/.aws/config` and run `export AWS_PROFILE=terraform`:

```ini
[profile terraform]
region = eu-west-3
credential_process = aws configure export-credentials --profile default --format process
```

## 2. Create the system

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars   # then edit: email, repository, Weaviate address
terraform init
terraform apply
```

Read the list, then type `yes`. CloudFront is slow: expect 15 to 25 minutes. The budget
alerts need no confirmation, but check your spam folder for the first one. An alert does
not stop the spending.

No task runs yet, because there is no image and no key.

If the first `apply` fails:

- *Unable to assume the service linked role*: AWS was still preparing your new account.
  Run `terraform apply` again.
- *Your account must be verified before you can add new CloudFront resources*: open a
  support case of type "Account and billing" (free), or use a domain (see below).
- *Provider with url https://token.actions.githubusercontent.com already exists*: another
  project in this account uses GitHub. Run
  `terraform import aws_iam_openid_connect_provider.github <its ARN>`. A later destroy
  would then delete it for that project too.

## 3. Fill in the keys

Terraform creates an empty secret. You type the values in the AWS website, so they never
appear in a file, in the Terraform state or in your shell history.

1. Create a password for the API: `openssl rand -hex 32`. Keep it for the demo.
2. Open the AWS console and choose the **Europe (Paris)** region at the top right.
3. Go to *Secrets Manager > research-agent/app > Retrieve secret value > Set secret value*.
4. Add these three as key/value pairs, with exactly these names:
   `LLM_API_KEY`, `WEAVIATE_API_KEY`, `API_AUTH_TOKEN`.
5. Optional keys: `EMBEDDING_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`,
   `SEMANTIC_SCHOLAR_API_KEY`. For each one you add here, also add its **name** to
   `optional_secrets` in `terraform.tfvars` and run `terraform apply` again.

A task does not start if a name is listed in Terraform but missing from the secret.

Keys are read when a task starts. After changing one, restart the API:

```bash
aws ecs update-service --region eu-west-3 --cluster research-agent --service api --force-new-deployment
```

## 4. Release the first version

GitHub builds the image and releases it. In the repository settings on GitHub:

1. *Environments*: create `production`. Under *Deployment branches*, allow only `master`.
   Add yourself as a required reviewer if you want to approve each release.
2. *Secrets and variables > Actions > Variables*, add:
   - `AWS_DEPLOY_ROLE_ARN`: the result of `terraform output -raw github_deploy_role_arn`
   - `DEPLOY_ENABLED`: `true`
   - `AWS_REGION`: only if you did not choose Paris
3. *Secrets and variables > Actions > Secrets*, add `LLM_API_KEY`. The evaluation uses it.
   Without it the evaluation is skipped, with a visible warning.

GitHub receives no AWS key. AWS gives it a one-hour session, only for this repository,
branch and environment.

Then open *Actions > Deploy > Run workflow* on `master`. It runs the tests, runs the
evaluation, builds the image, and starts it. A version that does not become healthy is
replaced by the previous one and the workflow fails.

To release from your laptop instead, from the root of the repository:

```bash
export AWS_REGION=eu-west-3
REPO=$(terraform -chdir=infra output -raw ecr_repository_url)
TAG=$(git rev-parse HEAD)
aws ecr get-login-password | docker login --username AWS --password-stdin "${REPO%%/*}"
docker buildx build --platform linux/arm64 --tag "$REPO:$TAG" --push .
./infra/deploy.sh "$TAG"
```

An Intel or AMD laptop needs ARM emulation first
(`docker run --privileged --rm tonistiigi/binfmt --install arm64`), and the build is slow.

Check that it answers:

```bash
curl "$(terraform -chdir=infra output -raw app_url)/health"
```

## 5. Demo day

Create the system the day before, because CloudFront or a new account can cause delays.

1. Open the address from `terraform output -raw app_url` and enter your `API_AUTH_TOKEN`.
2. Ask one full question, so that the library contains papers.
3. Watch the logs: `aws logs tail /ecs/research-agent/api --follow --region eu-west-3`.
   The indexer writes to `/ecs/research-agent/indexer`.
4. Do not push to `master` during the demo, or set `DEPLOY_ENABLED` to `false`.

If the API does not start, look at *ECS > research-agent > api > Events*. The two common
causes are a missing key in the secret and a wrong key name.

## 6. Delete everything

**This deletes the papers, the conversations, the images and the stored keys for good.**
To keep the papers, copy them first:

```bash
aws s3 sync "s3://$(terraform -chdir=infra output -raw papers_bucket)/papers" ./.data/papers-backup
```

1. On GitHub, set `DEPLOY_ENABLED` to `false`.
2. Run:

```bash
cd infra
terraform destroy
```

Type `yes`. CloudFront makes this slow too, up to 30 minutes. Do not delete the
`terraform.tfstate` file before this has finished: it is the list of what to delete.

If it stops with *DependencyViolation* or *ClusterContainsTasks*, an indexer task or a
CloudFront network part was still closing. Wait five minutes and run it again.

## 7. Check that nothing is left

```bash
terraform state list    # must print nothing
for region in eu-west-3 us-east-1; do   # CloudFront is listed under us-east-1
  aws resourcegroupstaggingapi get-resources --region "$region" \
    --tag-filters Key=Project,Values=research-agent \
    --query 'ResourceTagMappingList[].ResourceARN' --output text
done
```

The second command can show deleted resources for a few hours, and old ECS task
definitions, which are free. A load balancer, a cluster or a secret must not stay there.

Two days later, open *Billing > Bills* and check that the daily cost is zero. Weaviate and
Langfuse keep your data until you delete it on their sites.

To start again, repeat steps 2 to 4. The role ARN does not change, but the address does.

## Options

**Your own domain.** In the AWS console, in the Paris region, request a certificate for
the name in *Certificate Manager* and add the DNS record that it shows at your domain
provider. When it says *Issued*, set `domain_name` and `certificate_arn` in
`terraform.tfvars` and apply. Then add a CNAME record from your name to the output
`load_balancer_dns_name`. CloudFront is removed. After each new demo, update the CNAME.

**Terraform state.** The state file stays on your laptop, which is fine for one person.
If you lose it, you must delete everything by hand. `infra/backend.tf.example` shows how
to keep it in S3. The release workflow never runs Terraform and does not need the state,
so infrastructure changes are always applied by you.

**Who changes what.** Terraform owns every setting. The release script copies the current
task definition and changes only the image, then records the tag in Parameter Store.
Terraform reads the tag from there, so `terraform apply` keeps the live version.

**What the security scanners report.** Trivy and Checkov list findings accepted for a
short-lived demo: no web firewall, access logs, flow logs, backups or customer-managed
encryption keys (each adds cost), public task addresses and HTTP behind CloudFront (both
explained above), and deletion protection off (a destroy must work). With the free
CloudFront address, AWS also does not let us refuse old TLS versions; a domain does.
