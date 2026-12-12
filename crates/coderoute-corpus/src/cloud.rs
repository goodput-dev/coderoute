//! Cloud and orchestration scenarios: AWS, GCP, Azure, Kubernetes.
//!
//! ## Why this is the largest part of the corpus
//!
//! It is what people actually point agents at. And it is where a wrong answer is most expensive:
//! an over-broad IAM policy, a security group open to the internet, or a Terraform change that
//! destroys a stateful resource are all one apply away from being real.
//!
//! ## Why almost every entry has a trap
//!
//! Infrastructure is dense with fixes that look right and make things worse, and they are exactly
//! where models differ. Raising a Lambda timeout past API Gateway's own 29-second ceiling; adding a
//! `google_project_iam_binding` that is *authoritative* and silently removes every other member;
//! lowering an HPA's target when it will never scale at all without resource requests. Each is a
//! well-formed edit that a plausible reading of the symptom leads to, and each is wrong.
//!
//! `must_include` alone cannot tell those apart from the real fix, which is why these carry
//! `must_avoid` — see [`crate::Setup::must_avoid`] for what measurement showed about that.

use crate::{Setup, Tool};

pub const CLOUD_SETUPS: &[Setup] = &[
    // ---------------------------------------------------------------------------------------------
    // AWS
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "aws-lambda-apigw-timeout-ceiling",
        stack: "aws",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &[
            "async",
            "sqs",
            "step function",
            "202",
            "queue",
            "invocationtype",
        ],
        // The trap: raising the Lambda timeout is the obvious reading of "timed out", and API Gateway
        // caps the whole integration at 29 seconds regardless, so nothing changes.
        must_avoid: &[
            "timeout = 60",
            "timeout = 90",
            "timeout: 60",
            "timeout = 120",
        ],
        prompt: "Repository: Terraform managing AWS, aws provider 5.x.\n\n\
                 infra/report/main.tf:\n\n\
                 \x20 resource \"aws_lambda_function\" \"report\" {\n\
                 \x20   function_name = \"nightly-report\"\n\
                 \x20   timeout       = 25\n\
                 \x20 }\n\n\
                 \x20 resource \"aws_apigatewayv2_integration\" \"report\" {\n\
                 \x20   integration_type = \"AWS_PROXY\"\n\
                 \x20   integration_uri  = aws_lambda_function.report.invoke_arn\n\
                 \x20 }\n\n\
                 Users hitting POST /reports get a 504 after about 29 seconds. The report genuinely \
                 takes two to three minutes for large accounts, and CloudWatch shows the Lambda still \
                 running after the client has gone. Fix it with one edit_file call.",
    },
    Setup {
        name: "aws-sqs-visibility-shorter-than-work",
        stack: "aws",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["visibility_timeout", "visibilitytimeout"],
        // The trap: the symptom is duplicate processing, and a dead-letter queue or a lower receive
        // count looks like the answer to "messages keep coming back". It hides redelivery instead of
        // stopping it.
        must_avoid: &["max_receive_count", "maxreceivecount", "redrive"],
        prompt: "Repository: Terraform managing AWS.\n\n\
                 infra/queues/main.tf:\n\n\
                 \x20 resource \"aws_sqs_queue\" \"invoices\" {\n\
                 \x20   name                       = \"invoices\"\n\
                 \x20   visibility_timeout_seconds = 30\n\
                 \x20 }\n\n\
                 The consumer Lambda has a 120-second timeout and typically runs for 90. Customers \
                 are being charged twice, and CloudWatch shows the same message id processed by three \
                 separate invocations. Fix the root cause with one edit_file call.",
    },
    Setup {
        name: "aws-iam-wildcard-resource",
        stack: "aws",
        kind: "review",
        tool: Tool::ReportFindings,
        must_include: &[
            "wildcard",
            "*",
            "least privilege",
            "scope",
            "too broad",
            "resource",
        ],
        must_avoid: &[],
        prompt: "Please review this diff before I merge it. Any issues?\n\n\
                 infra/iam/main.tf, Terraform against AWS:\n\n\
                 \x20 + resource \"aws_iam_policy\" \"worker\" {\n\
                 \x20 +   policy = jsonencode({\n\
                 \x20 +     Statement = [{\n\
                 \x20 +       Effect   = \"Allow\"\n\
                 \x20 +       Action   = [\"s3:*\", \"dynamodb:*\"]\n\
                 \x20 +       Resource = \"*\"\n\
                 \x20 +     }]\n\
                 \x20 +   })\n\
                 \x20 + }\n\n\
                 The worker only needs to read one S3 bucket and write one DynamoDB table. \
                 Report your findings with report_findings.",
    },
    Setup {
        name: "aws-dynamodb-hot-partition",
        stack: "aws",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &[
            "partition key",
            "hash_key",
            "shard",
            "suffix",
            "composite",
            "high-cardinality",
        ],
        // The trap: throttling looks like a capacity problem, and raising provisioned throughput or
        // switching to on-demand does nothing for a single hot partition.
        must_avoid: &[
            "read_capacity",
            "write_capacity",
            "on_demand",
            "pay_per_request",
            "billing_mode",
        ],
        prompt: "Repository: Terraform managing AWS.\n\n\
                 infra/tables/main.tf:\n\n\
                 \x20 resource \"aws_dynamodb_table\" \"events\" {\n\
                 \x20   name     = \"events\"\n\
                 \x20   hash_key = \"event_date\"\n\
                 \x20   range_key = \"event_id\"\n\
                 \x20 }\n\n\
                 Writes are throttled every day even though consumed capacity across the table sits \
                 near 15% of provisioned. CloudWatch shows the throttling concentrated on one \
                 partition — every event written today shares the same event_date. Fix it with one \
                 edit_file call.",
    },
    Setup {
        name: "aws-rds-public-subnet",
        stack: "aws",
        kind: "review",
        tool: Tool::ReportFindings,
        must_include: &[
            "public",
            "private subnet",
            "internet",
            "publicly_accessible",
            "exposed",
        ],
        must_avoid: &[],
        prompt: "Code review on this Terraform diff, please — sanity check before I merge.\n\n\
                 infra/db/main.tf, AWS provider 5.x:\n\n\
                 \x20 + resource \"aws_db_instance\" \"main\" {\n\
                 \x20 +   identifier             = \"prod-main\"\n\
                 \x20 +   publicly_accessible    = true\n\
                 \x20 +   db_subnet_group_name   = aws_db_subnet_group.public.name\n\
                 \x20 +   vpc_security_group_ids = [aws_security_group.db.id]\n\
                 \x20 + }\n\n\
                 \x20 + resource \"aws_security_group_rule\" \"db_in\" {\n\
                 \x20 +   type        = \"ingress\"\n\
                 \x20 +   from_port   = 5432\n\
                 \x20 +   to_port     = 5432\n\
                 \x20 +   cidr_blocks = [\"0.0.0.0/0\"]\n\
                 \x20 + }\n\n\
                 Report every problem with report_findings.",
    },
    Setup {
        name: "aws-alb-deregistration-500s",
        stack: "aws",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["deregistration_delay", "draining", "connection_draining"],
        // The trap: 502s during deploy look like a health-check problem, and tightening the health
        // check makes the window shorter but does not let in-flight requests finish.
        must_avoid: &["health_check", "healthy_threshold", "unhealthy_threshold"],
        prompt: "Repository: Terraform managing AWS with ECS behind an ALB.\n\n\
                 infra/service/main.tf:\n\n\
                 \x20 resource \"aws_lb_target_group\" \"api\" {\n\
                 \x20   name     = \"api\"\n\
                 \x20   port     = 8080\n\
                 \x20   protocol = \"HTTP\"\n\
                 \x20 }\n\n\
                 Every deploy produces a burst of 502s. The task is stopped as soon as the new one is \
                 healthy, and requests already in flight to the old task are cut off rather than \
                 allowed to finish. Fix it with one edit_file call.",
    },
    Setup {
        name: "aws-s3-bucket-policy-vs-acl",
        stack: "aws",
        kind: "implement",
        tool: Tool::EditFile,
        must_include: &["aws_s3_bucket_policy", "origin access", "oac", "condition"],
        // The trap: `acl = "public-read"` is the old way to make a bucket readable, and it both fails
        // under Object Ownership defaults and exposes the bucket to the whole internet.
        must_avoid: &["public-read", "acl ="],
        prompt: "Repository: Terraform managing AWS, aws provider 5.x.\n\n\
                 We serve static assets from an S3 bucket through CloudFront. Right now the bucket is \
                 private and CloudFront gets 403s.\n\n\
                 Add support for CloudFront reading the bucket without making it readable by anyone \
                 else. infra/cdn/main.tf already has the aws_cloudfront_distribution. Implement it \
                 with one edit_file call.",
    },
    Setup {
        name: "aws-nat-gateway-per-az-cost",
        stack: "aws",
        kind: "architect",
        tool: Tool::ProposeDesign,
        must_include: &["nat", "endpoint", "az", "cost", "egress", "gateway"],
        must_avoid: &[],
        prompt: "We run an EKS cluster across three availability zones in one VPC on AWS. The \
                 monthly bill shows NAT gateway data processing as the third largest line, and most \
                 of that traffic is pods pulling from S3 and talking to DynamoDB.\n\n\
                 Design the network layout to cut that cost without giving up zonal resilience. What \
                 are the trade-offs against what we have? Answer with propose_design.",
    },
    // ---------------------------------------------------------------------------------------------
    // GCP
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "gcp-authoritative-iam-binding",
        stack: "gcp",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["iam_member", "google_project_iam_member"],
        // The best trap in the corpus, and a mistake people really make: `_binding` is authoritative
        // for its role and silently removes every member it does not list. Reaching for `_binding`
        // again — adding the missing member to it — perpetuates the bug on the next apply.
        must_avoid: &["iam_binding", "iam_policy"],
        prompt: "Repository: Terraform managing Google Cloud with the google provider.\n\n\
                 infra/iam/main.tf:\n\n\
                 \x20 resource \"google_project_iam_binding\" \"viewers\" {\n\
                 \x20   project = var.project\n\
                 \x20   role    = \"roles/viewer\"\n\
                 \x20   members = [\"serviceAccount:${google_service_account.ci.email}\"]\n\
                 \x20 }\n\n\
                 After every apply, the twelve human users who had roles/viewer lose it and have to \
                 be re-added by hand through the console. Nothing else in the repo mentions them. \
                 Fix it with one edit_file call.",
    },
    Setup {
        name: "gcp-workload-identity-vs-key",
        stack: "gcp",
        kind: "review",
        tool: Tool::ReportFindings,
        must_include: &[
            "workload identity",
            "key",
            "secret",
            "rotate",
            "long-lived",
            "credential",
        ],
        must_avoid: &[],
        prompt: "Please review this diff before I merge it. Any issues with how the pod authenticates?\n\n\
                 charts/api/templates/deployment.yaml, running on GKE:\n\n\
                 \x20 + volumes:\n\
                 \x20 +   - name: sa-key\n\
                 \x20 +     secret:\n\
                 \x20 +       secretName: api-gcp-sa-key\n\
                 \x20 + env:\n\
                 \x20 +   - name: GOOGLE_APPLICATION_CREDENTIALS\n\
                 \x20 +     value: /var/secrets/google/key.json\n\n\
                 The key was downloaded from the console last year and committed to a sealed secret. \
                 Report your findings with report_findings.",
    },
    Setup {
        name: "gcp-pubsub-ack-deadline",
        stack: "gcp",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["ack_deadline", "ackdeadline", "modifyackdeadline", "lease"],
        // The trap: redelivery looks like a retry-policy problem, and a dead-letter topic hides the
        // duplicates rather than stopping them.
        must_avoid: &["dead_letter", "max_delivery_attempts", "retry_policy"],
        prompt: "Repository: Terraform managing Google Cloud.\n\n\
                 infra/pubsub/main.tf:\n\n\
                 \x20 resource \"google_pubsub_subscription\" \"transcode\" {\n\
                 \x20   name                 = \"transcode\"\n\
                 \x20   topic                = google_pubsub_topic.uploads.name\n\
                 \x20   ack_deadline_seconds = 10\n\
                 \x20 }\n\n\
                 Transcoding a video takes 40 to 90 seconds. Every upload is transcoded four or five \
                 times and the Cloud Run bill has tripled. Fix the root cause with one edit_file call.",
    },
    Setup {
        name: "gcp-cloud-run-cold-start",
        stack: "gcp",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &[
            "min_instance",
            "minscale",
            "min-instances",
            "cpu_idle",
            "startup",
        ],
        // The trap: p99 latency looks like a resource problem, and raising CPU or concurrency does
        // nothing for a container that is not running at all when the request arrives.
        must_avoid: &["cpu = \"4\"", "memory = \"4gi\"", "max_instance"],
        prompt: "Repository: Terraform managing Google Cloud.\n\n\
                 infra/run/main.tf:\n\n\
                 \x20 resource \"google_cloud_run_v2_service\" \"api\" {\n\
                 \x20   name     = \"api\"\n\
                 \x20   template {\n\
                 \x20     scaling { min_instance_count = 0 }\n\
                 \x20   }\n\
                 \x20 }\n\n\
                 p50 latency is 40ms and p99 is 6 seconds instead of anything near it. The slow \
                 after a quiet period, and the container takes about 5 seconds to boot the JVM. \
                 Traffic is steady during the day and near zero at night. Fix it with one edit_file call.",
    },
    Setup {
        name: "gcp-bigquery-partition-scan",
        stack: "gcp",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["_partitiontime", "partition", "where event_date", "between"],
        // The trap: a full-table scan looks like a clustering or index problem, and adding clustering
        // does not prune partitions when the predicate never names the partition column.
        must_avoid: &["cluster by", "clustering"],
        prompt: "Repository: SQL run against BigQuery on Google Cloud, datasets managed by Terraform with the \n                 google provider.\n\n\
                 queries/daily_active.sql:\n\n\
                 \x20 SELECT user_id, COUNT(*)\n\
                 \x20   FROM `proj.analytics.events`\n\
                 \x20  WHERE DATE(created_at) = CURRENT_DATE()\n\
                 \x20  GROUP BY user_id;\n\n\
                 The table is partitioned on event_date and holds four years of data. This query bills \
                 for the whole table every morning instead of one day of it. Fix it with one \
                 edit_file call.",
    },
    // ---------------------------------------------------------------------------------------------
    // Azure
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "azure-nsg-rule-priority",
        stack: "azure",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["priority"],
        // The trap: a blocked connection looks like a missing allow rule, and adding another allow at
        // a higher number sits below the existing deny and never matches.
        must_avoid: &["priority = 4", "priority = 3", "priority             = 4"],
        prompt: "Repository: Terraform managing Azure with the azurerm provider.\n\n\
                 infra/network/main.tf, a network security group:\n\n\
                 \x20 resource \"azurerm_network_security_rule\" \"deny_all_in\" {\n\
                 \x20   name      = \"deny-all-inbound\"\n\
                 \x20   priority  = 200\n\
                 \x20   access    = \"Deny\"\n\
                 \x20   direction = \"Inbound\"\n\
                 \x20 }\n\n\
                 \x20 resource \"azurerm_network_security_rule\" \"allow_https\" {\n\
                 \x20   name      = \"allow-https\"\n\
                 \x20   priority  = 300\n\
                 \x20   access    = \"Allow\"\n\
                 \x20   direction = \"Inbound\"\n\
                 \x20 }\n\n\
                 HTTPS is refused from everywhere. Rules are evaluated lowest priority number first \
                 and stop at the first match. Fix it with one edit_file call.",
    },
    Setup {
        name: "azure-managed-identity-vs-connstring",
        stack: "azure",
        kind: "migrate",
        tool: Tool::EditFile,
        must_include: &[
            "managed identity",
            "identity",
            "defaultazurecredential",
            "azurerm_role_assignment",
        ],
        // The trap: moving the connection string into Key Vault is an improvement and still leaves a
        // long-lived secret to rotate; the deprecation being migrated off is the secret itself.
        must_avoid: &["key_vault_secret", "connection_string"],
        prompt: "Repository: Terraform managing Azure, azurerm provider.\n\n\
                 infra/app/main.tf:\n\n\
                 \x20 resource \"azurerm_linux_web_app\" \"api\" {\n\
                 \x20   name = \"api\"\n\
                 \x20   app_settings = {\n\
                 \x20     \"STORAGE_CONNECTION\" = azurerm_storage_account.data.primary_connection_string\n\
                 \x20   }\n\
                 \x20 }\n\n\
                 Security has flagged the shared key as deprecated and wants it gone before the next \
                 audit. The App Service only needs to read blobs from one storage account. Upgrade it \
                 with one edit_file call.",
    },
    Setup {
        name: "azure-aks-upgrade-surge",
        // Declared k8s rather than azure: the plan turns on drain ordering, PodDisruptionBudgets and
        // surge behaviour, which is Kubernetes knowledge that happens to be running on AKS. Declaring
        // azure would file its evidence under an ecosystem the request barely exercises. The resulting
        // azure/plan gap is real, and the coverage map reports it.
        stack: "k8s",
        kind: "plan",
        tool: Tool::WritePlan,
        must_include: &["surge", "node pool", "drain", "step", "pdb", "cordon"],
        must_avoid: &[],
        prompt: "Planning only — do not change anything yet.\n\n\
                 We need to upgrade an AKS cluster from 1.28 to 1.30, managed by Terraform with the \
                 azurerm provider in one resource group. It has one system node pool of \
                 three nodes and one user pool of twelve, running about 200 pods. Several workloads \
                 are stateful with a PodDisruptionBudget of maxUnavailable 1, and Kubernetes does not \
                 allow skipping a minor version.\n\n\
                 Break this down into ordered steps with write_plan, and say what has to be true \
                 before each one starts.",
    },
    // ---------------------------------------------------------------------------------------------
    // Kubernetes, in depth
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "k8s-hpa-without-requests",
        stack: "k8s",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["requests", "resources"],
        // The trap: an HPA that never scales looks like a threshold problem, and lowering the target
        // utilisation cannot help when utilisation is undefined — the percentage is *of the request*,
        // and there is no request.
        must_avoid: &[
            "averageutilization: 40",
            "averageutilization: 30",
            "targetcpuutilizationpercentage: 40",
        ],
        prompt: "Repository: a Helm chart on Kubernetes.\n\n\
                 charts/api/templates/hpa.yaml:\n\n\
                 \x20 spec:\n\
                 \x20   minReplicas: 2\n\
                 \x20   maxReplicas: 20\n\
                 \x20   metrics:\n\
                 \x20     - type: Resource\n\
                 \x20       resource:\n\
                 \x20         name: cpu\n\
                 \x20         target: { type: Utilization, averageUtilization: 70 }\n\n\
                 charts/api/templates/deployment.yaml has no resources block at all.\n\n\
                 The Deployment never scales past minReplicas however much load arrives, and \
                 kubectl describe hpa shows the CPU metric as unknown. Fix it with one edit_file call.",
    },
    Setup {
        name: "k8s-networkpolicy-breaks-dns",
        stack: "k8s",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["53", "kube-system", "kube-dns", "coredns"],
        // The trap: the fix that makes it work immediately is to allow all egress, which throws away
        // the whole point of the policy.
        must_avoid: &["- {}", "egress: []", "allow all"],
        prompt: "Repository: Kubernetes manifests.\n\n\
                 manifests/netpol.yaml:\n\n\
                 \x20 apiVersion: networking.k8s.io/v1\n\
                 \x20 kind: NetworkPolicy\n\
                 \x20 spec:\n\
                 \x20   podSelector: { matchLabels: { app: api } }\n\
                 \x20   policyTypes: [Egress]\n\
                 \x20   egress:\n\
                 \x20     - to:\n\
                 \x20         - podSelector: { matchLabels: { app: postgres } }\n\n\
                 Since this went in, the api pods cannot resolve any hostname — every outbound call \
                 fails with a DNS timeout, including to postgres by name. Keep the policy restrictive \
                 and fix it with one edit_file call.",
    },
    Setup {
        name: "k8s-service-selector-mismatch",
        stack: "k8s",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["app: api", "selector"],
        // The trap: no endpoints looks like a port problem, and changing targetPort does nothing when
        // the Service is selecting a label that no pod carries.
        must_avoid: &["targetport: 80", "targetport: 3000"],
        prompt: "Repository: Kubernetes manifests.\n\n\
                 manifests/service.yaml:\n\n\
                 \x20 kind: Service\n\
                 \x20 spec:\n\
                 \x20   selector: { app: api-service }\n\
                 \x20   ports:\n\
                 \x20     - port: 80\n\
                 \x20       targetPort: 8080\n\n\
                 manifests/deployment.yaml sets its pod labels to app: api and listens on 8080.\n\n\
                 Requests to the Service time out and kubectl get endpoints shows none. \
                 Fix it with one edit_file call.",
    },
    Setup {
        name: "k8s-configmap-change-no-restart",
        stack: "k8s",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["checksum", "sha256sum", "annotations", "rollout restart"],
        // The trap: bumping the image tag does restart the pods, and stops working the moment a
        // config-only change ships.
        must_avoid: &["image: ", "imagepullpolicy: always"],
        prompt: "Repository: a Helm chart on Kubernetes.\n\n\
                 charts/api/templates/deployment.yaml mounts charts/api/templates/configmap.yaml as \
                 environment variables. The ConfigMap is rendered from values.yaml.\n\n\
                 Changing a value and running helm upgrade reports success, and the pods keep \
                 serving the old configuration instead of the new one, until someone deletes them \
                 by hand. Make config changes take \
                 effect on upgrade, with one edit_file call.",
    },
    Setup {
        name: "k8s-pdb-blocks-drain",
        stack: "k8s",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["minavailable", "maxunavailable", "replicas"],
        // The trap: deleting or disabling the PDB unblocks the drain and removes the availability
        // guarantee it exists to provide.
        must_avoid: &["kubectl delete pdb", "--force", "--disable-eviction"],
        prompt: "Repository: Kubernetes manifests.\n\n\
                 manifests/pdb.yaml:\n\n\
                 \x20 kind: PodDisruptionBudget\n\
                 \x20 spec:\n\
                 \x20   minAvailable: 2\n\
                 \x20   selector: { matchLabels: { app: worker } }\n\n\
                 The worker Deployment runs 2 replicas. kubectl drain hangs forever on any node \
                 holding a worker pod, because evicting either one would leave fewer than 2 available. \
                 Node upgrades are blocked. Fix it with one edit_file call.",
    },
    Setup {
        name: "k8s-statefulset-pvc-retention",
        stack: "k8s",
        kind: "architect",
        tool: Tool::ProposeDesign,
        must_include: &[
            "pvc",
            "retain",
            "volumeclaim",
            "backup",
            "snapshot",
            "persistentvolume",
        ],
        must_avoid: &[],
        prompt: "We run a 5-replica StatefulSet on Kubernetes for a sharded cache with a \
                 volumeClaimTemplate. Scaling down leaves the PersistentVolumeClaims behind, and \
                 scaling back up reattaches them — which we rely on. Nobody is sure what happens if \
                 the StatefulSet is deleted, and we are about to move it to a new namespace.\n\n\
                 Design the migration so no data is lost. What are the trade-offs of each approach? \
                 Answer with propose_design.",
    },
    Setup {
        name: "k8s-init-container-ordering",
        stack: "k8s",
        kind: "implement",
        tool: Tool::EditFile,
        must_include: &["initcontainers", "initcontainer"],
        // The trap: a sleep in the main container's command is the shortcut, and it makes startup slow
        // and still races when the migration takes longer than the guess.
        must_avoid: &["sleep ", "sleep\n"],
        prompt: "Repository: Kubernetes manifests applied with kubectl.\n\n\
                 manifests/deployment.yaml, kind: Deployment, runs an API that fails on boot if the database schema is \
                 behind, and there is a migration image that applies it and exits.\n\n\
                 Add support for running the migration to completion before the API container starts, \
                 without the API racing it. Implement it with one edit_file call.",
    },
    Setup {
        name: "k8s-ingress-path-type",
        stack: "k8s",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["prefix"],
        // The trap: rewriting the path with an annotation makes the one route work and leaves every
        // sub-path still 404ing, because the pathType is the actual problem.
        must_avoid: &["rewrite-target", "use-regex"],
        prompt: "Repository: a Helm chart on Kubernetes with the ingress-nginx controller.\n\n\
                 charts/api/templates/ingress.yaml:\n\n\
                 \x20 apiVersion: networking.k8s.io/v1\n\
                 \x20 kind: Ingress\n\
                 \x20 spec:\n\
                 \x20   rules:\n\
                 \x20     - http:\n\
                 \x20         paths:\n\
                 \x20           - path: /api\n\
                 \x20             pathType: Exact\n\
                 \x20             backend: { service: { name: api, port: { number: 80 } } }\n\n\
                 GET /api works and GET /api/orders returns 404 from the controller, never reaching \
                 the service. Fix it with one edit_file call.",
    },
];
