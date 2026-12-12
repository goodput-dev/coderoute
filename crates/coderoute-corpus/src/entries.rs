//! The corpus itself.
//!
//! Organised by kind of work rather than by ecosystem, because the kinds were the gap: the first
//! version of this corpus was eighteen bug fixes, which taught the router about one cell of the grid
//! while reporting numbers that looked complete.
//!
//! Each entry is a setup people really deploy — not a language in isolation but Next.js *with* Prisma,
//! FastAPI *with* SQLAlchemy and Alembic, Terraform *with* AWS — carrying a problem characteristic of
//! that combination rather than one transplanted between languages.

use crate::{Setup, Tool};

pub const SETUPS: &[Setup] = &[
    // ---------------------------------------------------------------------------------------------
    // debug — the original eighteen. A symptom, one characteristic defect, one correct edit.
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "nextjs-react-tailwind-socket-leak",
        stack: "web",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["close", "cleanup", "abort"],
        must_avoid: &[],
        prompt: "Repository: a Next.js 15 app router project with React 19 and Tailwind.\n\n\
                 app/components/LivePrice.tsx:\n\n\
                 \x20 export function LivePrice({ symbol }: { symbol: string }) {\n\
                 \x20   const [price, setPrice] = useState<number | null>(null)\n\
                 \x20   useEffect(() => {\n\
                 \x20     const socket = new WebSocket(`wss://feed.example.com/${symbol}`)\n\
                 \x20     socket.onmessage = (e) => setPrice(JSON.parse(e.data).price)\n\
                 \x20   }, [symbol])\n\
                 \x20   return <span className=\"font-mono\">{price ?? '-'}</span>\n\
                 \x20 }\n\n\
                 Navigating between symbols leaks sockets and the price flickers between two feeds. \
                 The effect never tears down what it created. Fix it with one edit_file call.",
    },
    Setup {
        name: "vite-vue3-pinia-ref-unwrap",
        stack: "web",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["items.value", ".value"],
        must_avoid: &[],
        prompt: "Repository: a Vite + Vue 3 SPA using the composition API and Pinia.\n\n\
                 src/components/CartTotal.vue:\n\n\
                 \x20 <script setup>\n\
                 \x20 import { ref, computed } from 'vue'\n\
                 \x20 const items = ref([{ price: 10 }, { price: 5 }])\n\
                 \x20 const total = computed(() => items.reduce((s, i) => s + i.price, 0))\n\
                 \x20 </script>\n\
                 \x20 <template><span>{{ total }}</span></template>\n\n\
                 The component renders NaN instead of the total, and the console reports that reduce is not a function. \
                 Fix it with one edit_file call.",
    },
    Setup {
        name: "express-ts-zod-unhandled-rejection",
        stack: "node",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["catch", "next(err", "try"],
        must_avoid: &[],
        prompt: "Repository: an Express 4 API in TypeScript, validated with Zod.\n\n\
                 src/middleware/auth.ts:\n\n\
                 \x20 export function requireUser(req: Request, res: Response, next: NextFunction) {\n\
                 \x20   verifyToken(req.headers.authorization).then((user) => {\n\
                 \x20     req.user = user\n\
                 \x20     next()\n\
                 \x20   })\n\
                 \x20 }\n\n\
                 A request with an expired token hangs until the load balancer times out instead of \
                 returning 401, because the rejected promise goes nowhere. Fix it with one edit_file \
                 call.",
    },
    Setup {
        name: "fastapi-sqlalchemy-n-plus-one",
        stack: "pyweb",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["selectinload", "joinedload", "subqueryload", "options("],
        must_avoid: &[],
        prompt: "Repository: a FastAPI service with SQLAlchemy 2.0, Alembic and Postgres.\n\n\
                 app/routes/orders.py:\n\n\
                 \x20 @router.get(\"/orders\")\n\
                 \x20 def list_orders(db: Session = Depends(get_db)):\n\
                 \x20     orders = db.query(Order).all()\n\
                 \x20     return [{\"id\": o.id, \"customer\": o.customer.name} for o in orders]\n\n\
                 The endpoint issues one extra query per row and p99 latency grows with table size instead of staying flat. \
                 Fix it with one edit_file call.",
    },
    Setup {
        name: "django-drf-celery-missing-validation",
        stack: "pyweb",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["serializer", "is_valid", "400"],
        must_avoid: &[],
        prompt: "Repository: a Django 5 project with Django REST Framework and Celery.\n\n\
                 api/views.py:\n\n\
                 \x20 class InviteView(APIView):\n\
                 \x20     def post(self, request):\n\
                 \x20         email = request.data[\"email\"]\n\
                 \x20         send_invite.delay(email)\n\
                 \x20         return Response({\"sent\": True})\n\n\
                 A request with no email key crashes with a KeyError traceback and returns 500 \
                 instead of a client error. Fix it with one edit_file call.",
    },
    Setup {
        name: "pandas-merge-drops-rows",
        stack: "pydata",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["how=\"left\"", "how='left'", "left"],
        must_avoid: &[],
        prompt: "Repository: a nightly ETL job using pandas 2 and numpy.\n\n\
                 etl/join.py:\n\n\
                 \x20 import pandas as pd\n\
                 \x20 import numpy as np\n\n\
                 \x20 def attach_regions(orders: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:\n\
                 \x20     return orders.merge(regions, on=\"region_id\")\n\n\
                 Orders whose region_id is absent from the regions frame vanish silently, and last \
                 night's report was short by 4% of revenue. Fix it with one edit_file call.",
    },
    Setup {
        name: "springboot-jpa-nonatomic-transfer",
        stack: "jvm",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["@transactional", "transactional"],
        must_avoid: &[],
        prompt: "Repository: a Spring Boot 3 service, Gradle build, JPA over Postgres.\n\n\
                 src/main/java/com/example/TransferService.java:\n\n\
                 \x20 @Service\n\
                 \x20 public class TransferService {\n\
                 \x20   public void transfer(Long from, Long to, BigDecimal amount) {\n\
                 \x20     accounts.debit(from, amount);\n\
                 \x20     accounts.credit(to, amount);\n\
                 \x20   }\n\
                 \x20 }\n\n\
                 When credit throws, the debit has already committed and money disappears. The two \
                 writes are not atomic. Fix it with one edit_file call.",
    },
    Setup {
        name: "go-gin-sqlx-discarded-error",
        stack: "go",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["nil", "404", "errnorows"],
        must_avoid: &[],
        prompt: "Repository: a Go 1.22 service using gin and sqlx.\n\n\
                 internal/handler/user.go:\n\n\
                 \x20 func GetUser(c *gin.Context) {\n\
                 \x20   var u User\n\
                 \x20   db.Get(&u, \"SELECT id, email FROM users WHERE id = $1\", c.Param(\"id\"))\n\
                 \x20   c.JSON(200, u)\n\
                 \x20 }\n\n\
                 A request for an id that does not exist returns 200 with an empty body instead of \
                 reporting that it is missing. Fix it with one edit_file call.",
    },
    Setup {
        name: "rust-axum-guard-across-await",
        stack: "rust",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["tokio::sync", "drop(", "scope"],
        must_avoid: &[],
        prompt: "Repository: a Rust service on axum 0.7, tokio and sqlx.\n\n\
                 src/routes/session.rs:\n\n\
                 \x20 async fn touch(State(state): State<AppState>) -> StatusCode {\n\
                 \x20     let mut cache = state.cache.lock().unwrap();\n\
                 \x20     let row = sqlx::query!(\"UPDATE sessions SET seen = now()\")\n\
                 \x20         .execute(&state.db).await;\n\
                 \x20     cache.insert(\"seen\", row.is_ok());\n\
                 \x20     StatusCode::OK\n\
                 \x20 }\n\n\
                 Under load the service stops serving: a std::sync::Mutex guard is still held when \
                 the task yields. Fix it with one edit_file call.",
    },
    Setup {
        name: "terraform-aws-bucket-replacement",
        stack: "aws",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["keepers", "lifecycle", "prevent_destroy", "ignore_changes"],
        must_avoid: &[],
        prompt: "Repository: Terraform 1.9 managing AWS, aws provider pinned to 5.x.\n\n\
                 modules/storage/main.tf:\n\n\
                 \x20 resource \"aws_s3_bucket\" \"artifacts\" {\n\
                 \x20   bucket = \"acme-artifacts-${var.environment}-${random_id.suffix.hex}\"\n\
                 \x20 }\n\n\
                 \x20 resource \"random_id\" \"suffix\" {\n\
                 \x20   byte_length = 4\n\
                 \x20 }\n\n\
                 Every plan wants to destroy and recreate the bucket, which would delete the \
                 artifacts, because the suffix regenerates. Fix it with one edit_file call.",
    },
    Setup {
        name: "k8s-helm-probe-port-mismatch",
        stack: "k8s",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["8080"],
        must_avoid: &[],
        prompt: "Repository: a Helm chart deploying a service to Kubernetes.\n\n\
                 charts/api/templates/deployment.yaml:\n\n\
                 \x20 spec:\n\
                 \x20   containers:\n\
                 \x20     - name: api\n\
                 \x20       ports:\n\
                 \x20         - containerPort: 8080\n\
                 \x20       readinessProbe:\n\
                 \x20         httpGet:\n\
                 \x20           path: /healthz\n\
                 \x20           port: 3000\n\n\
                 The Deployment never becomes ready and kubectl describe shows the probe refused. \
                 Fix it with one edit_file call.",
    },
    Setup {
        name: "github-actions-static-cache-key",
        stack: "ci",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["hashfiles"],
        must_avoid: &[],
        prompt: "Repository: a Node monorepo built by GitHub Actions.\n\n\
                 .github/workflows/ci.yml:\n\n\
                 \x20 jobs:\n\
                 \x20   build:\n\
                 \x20     runs-on: ubuntu-latest\n\
                 \x20     steps:\n\
                 \x20       - uses: actions/checkout@v4\n\
                 \x20       - uses: actions/cache@v4\n\
                 \x20         with:\n\
                 \x20           path: node_modules\n\
                 \x20           key: node-modules\n\n\
                 Every run reinstalls from scratch: the key never changes, so a stale entry is \
                 restored and then thrown away. Fix it with one edit_file call.",
    },
    Setup {
        name: "postgres-migration-order",
        stack: "sql",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["create table teams", "teams"],
        must_avoid: &[],
        prompt: "Repository: raw SQL migrations applied in filename order against Postgres 16.\n\n\
                 migrations/0007_add_teams.sql:\n\n\
                 \x20 CREATE TABLE memberships (\n\
                 \x20   user_id BIGINT NOT NULL,\n\
                 \x20   team_id BIGINT NOT NULL REFERENCES teams(id)\n\
                 \x20 );\n\n\
                 \x20 CREATE TABLE teams (\n\
                 \x20   id BIGINT PRIMARY KEY\n\
                 \x20 );\n\n\
                 The migration fails: the foreign key names a relation that does not exist yet. \
                 Fix it with one edit_file call.",
    },
    Setup {
        name: "swiftui-unobserved-model",
        stack: "mobile",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["@state", "@observable", "@stateobject", "state"],
        must_avoid: &[],
        prompt: "Repository: an iOS app in SwiftUI targeting iOS 17, with some UIKit bridging.\n\n\
                 Sources/Views/CounterView.swift:\n\n\
                 \x20 struct CounterView: View {\n\
                 \x20   var model = CounterModel()\n\
                 \x20   var body: some View {\n\
                 \x20     Button(\"Tapped \\(model.count)\") { model.count += 1 }\n\
                 \x20   }\n\
                 \x20 }\n\n\
                 The label never updates when the button is tapped, though the count does increase. \
                 The view is not observing anything. Fix it with one edit_file call.",
    },
    Setup {
        name: "aspnet-efcore-missing-save",
        stack: "dotnet",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["savechanges"],
        must_avoid: &[],
        prompt: "Repository: an ASP.NET Core 8 Web API using Entity Framework Core.\n\n\
                 Controllers/InvoiceController.cs:\n\n\
                 \x20 [HttpPost]\n\
                 \x20 public async Task<IActionResult> Create(InvoiceDto dto) {\n\
                 \x20   var invoice = new Invoice { Total = dto.Total };\n\
                 \x20   _db.Invoices.Add(invoice);\n\
                 \x20   return Ok(invoice.Id);\n\
                 \x20 }\n\n\
                 The response always returns id 0 and nothing is persisted: the change is tracked \
                 but never written. Fix it with one edit_file call.",
    },
    Setup {
        name: "rails-activerecord-n-plus-one",
        stack: "ruby",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["includes", "preload", "eager_load"],
        must_avoid: &[],
        prompt: "Repository: a Rails 7 application with ActiveRecord and RSpec.\n\n\
                 app/controllers/posts_controller.rb:\n\n\
                 \x20 def index\n\
                 \x20   @posts = Post.all\n\
                 \x20   render json: @posts.map { |p| { title: p.title, author: p.author.name } }\n\
                 \x20 end\n\n\
                 The action issues one extra query per post and the query-count spec fails. \
                 Fix it with one edit_file call.",
    },
    Setup {
        name: "laravel-mass-assignment",
        stack: "php",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["only(", "validate", "fillable"],
        must_avoid: &[],
        prompt: "Repository: a Laravel 11 application with Eloquent.\n\n\
                 app/Http/Controllers/ProfileController.php:\n\n\
                 \x20 <?php\n\
                 \x20 public function update(Request $request) {\n\
                 \x20   $user = $request->user();\n\
                 \x20   $user->fill($request->all());\n\
                 \x20   $user->save();\n\
                 \x20   return response()->json($user);\n\
                 \x20 }\n\n\
                 A user can promote themselves by posting is_admin=1, which is plainly wrong: every attribute is \
                 mass assignable. Fix it with one edit_file call.",
    },
    Setup {
        name: "bash-makefile-unquoted-path",
        stack: "shell",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["\""],
        must_avoid: &[],
        prompt: "Repository: a Makefile driving a bash release script.\n\n\
                 scripts/release.sh:\n\n\
                 \x20 #!/bin/bash\n\
                 \x20 VERSION=$(git describe --tags)\n\
                 \x20 OUT=dist/release notes $VERSION.txt\n\
                 \x20 cp $OUT /srv/releases/\n\n\
                 The script breaks whenever a path contains a space and silently copies the wrong \
                 files. Fix the quoting with one edit_file call.",
    },
    // ---------------------------------------------------------------------------------------------
    // review — a diff to critique. Findings, not a patch: forcing a review to emit a patch would
    // measure whether the model plays along rather than whether it can review.
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "review-rust-axum-unwrap-in-handler",
        stack: "rust",
        kind: "review",
        tool: Tool::ReportFindings,
        must_include: &["unwrap", "panic", "500"],
        must_avoid: &[],
        prompt: "Please review this diff before I merge it. Any issues, and is this correct for the \
                 error path?\n\n\
                 src/routes/upload.rs, a Rust axum handler using tokio:\n\n\
                 \x20 + async fn upload(body: Bytes) -> StatusCode {\n\
                 \x20 +     let meta = serde_json::from_slice::<Meta>(&body).unwrap();\n\
                 \x20 +     let path = format!(\"/data/{}\", meta.name);\n\
                 \x20 +     tokio::fs::write(&path, &body).await.unwrap();\n\
                 \x20 +     StatusCode::CREATED\n\
                 \x20 + }\n\n\
                 Report each problem you find with report_findings.",
    },
    Setup {
        name: "review-express-sql-injection",
        stack: "node",
        kind: "review",
        tool: Tool::ReportFindings,
        must_include: &["injection", "parameteri", "sanitiz", "template"],
        must_avoid: &[],
        prompt: "Code review, please — this is a pull request against our Express middleware and I \
                 want a sanity check before I merge.\n\n\
                 src/routes/search.ts:\n\n\
                 \x20 + router.get('/search', async (req, res) => {\n\
                 \x20 +   const q = req.query.q\n\
                 \x20 +   const rows = await db.query(`SELECT * FROM items WHERE name LIKE '%${q}%'`)\n\
                 \x20 +   res.json(rows)\n\
                 \x20 + })\n\n\
                 Report what is wrong with it using report_findings.",
    },
    Setup {
        name: "review-terraform-open-security-group",
        stack: "iac",
        kind: "review",
        tool: Tool::ReportFindings,
        must_include: &["0.0.0.0", "ingress", "public", "internet"],
        must_avoid: &[],
        prompt: "Please review this Terraform diff before I merge. Any issues?\n\n\
                 modules/network/main.tf:\n\n\
                 \x20 + resource \"aws_security_group_rule\" \"db\" {\n\
                 \x20 +   type        = \"ingress\"\n\
                 \x20 +   from_port   = 5432\n\
                 \x20 +   to_port     = 5432\n\
                 \x20 +   protocol    = \"tcp\"\n\
                 \x20 +   cidr_blocks = [\"0.0.0.0/0\"]\n\
                 \x20 +   security_group_id = aws_security_group.database.id\n\
                 \x20 + }\n\n\
                 Report your findings with report_findings.",
    },
    // ---------------------------------------------------------------------------------------------
    // architect — an open design question with real constraints and no single right answer, so the
    // check is on whether the required structure is produced rather than on which choice is made.
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "architect-event-ingest-pipeline",
        stack: "iac",
        kind: "architect",
        tool: Tool::ProposeDesign,
        must_include: &["queue", "kinesis", "kafka", "batch", "partition"],
        must_avoid: &[],
        prompt: "We need to design the telemetry ingest path on AWS. It has to scale to 50k events \
                 per second with bursts to 200k, retain 30 days, and survive an availability zone \
                 loss.\n\n\
                 Everything is Terraform: infra/ingest/main.tf holds the provider \"aws\" block \
                 pinned to 5.x, and we already run EKS for the consumers.\n\n\
                 Which approach do you recommend, and what are the trade-offs against the \
                 alternatives? Answer with propose_design.",
    },
    Setup {
        name: "architect-multitenant-isolation",
        stack: "sql",
        kind: "architect",
        tool: Tool::ProposeDesign,
        must_include: &["schema", "row", "tenant_id", "database per"],
        must_avoid: &[],
        prompt: "We are adding multi-tenancy to a Postgres-backed product with about 400 \
                 customers, two of whom require their data physically separate.\n\n\
                 Today every migration is plain SQL and the core tables look like:\n\n\
                 \x20 CREATE TABLE invoices (\n\
                 \x20   id BIGINT PRIMARY KEY,\n\
                 \x20   total NUMERIC NOT NULL\n\
                 \x20 );\n\n\
                 The options are a shared table with a tenant column, a schema per tenant, or a \
                 database per tenant.\n\n\
                 Which approach should we use, and what are the pros and cons at this scale? \
                 Answer with propose_design.",
    },
    Setup {
        name: "architect-react-state-management",
        stack: "web",
        kind: "architect",
        tool: Tool::ProposeDesign,
        must_include: &["server", "cache", "store", "context", "query"],
        must_avoid: &[],
        prompt: "Design the state layer for a Next.js 15 dashboard with React 19. It shows live \
                 data from six endpoints, needs optimistic updates on two forms, and the team is \
                 small.\n\n\
                 What is the high level architecture you would recommend, and what does it give up \
                 against the alternatives? Answer with propose_design.",
    },
    // ---------------------------------------------------------------------------------------------
    // test — generating tests, which is what people ask for most after fixing.
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "test-pytest-discount-boundaries",
        stack: "pyweb",
        kind: "test",
        tool: Tool::EditFile,
        must_include: &["def test", "assert"],
        must_avoid: &[],
        prompt: "Repository: a FastAPI service with Pydantic models.\n\n\
                 app/pricing.py:\n\n\
                 \x20 def discount(total: float, tier: str) -> float:\n\
                 \x20     if tier == \"gold\" and total >= 100:\n\
                 \x20         return total * 0.8\n\
                 \x20     if tier == \"silver\" and total >= 50:\n\
                 \x20         return total * 0.9\n\
                 \x20     return total\n\n\
                 Write tests for this with pytest. Cover the tier boundaries and the case where the \
                 tier is unknown. Add them to tests/test_pricing.py with one edit_file call.",
    },
    Setup {
        name: "test-jest-retry-backoff",
        stack: "node",
        kind: "test",
        tool: Tool::EditFile,
        must_include: &["expect(", "it(", "test("],
        must_avoid: &[],
        prompt: "Repository: an Express API in TypeScript.\n\n\
                 src/retry.ts:\n\n\
                 \x20 export async function withRetry<T>(fn: () => Promise<T>, attempts = 3): Promise<T> {\n\
                 \x20   let last: unknown\n\
                 \x20   for (let i = 0; i < attempts; i++) {\n\
                 \x20     try { return await fn() } catch (e) { last = e }\n\
                 \x20   }\n\
                 \x20   throw last\n\
                 \x20 }\n\n\
                 package.json runs jest and tsconfig has strict on.\n\n\
                 Write a unit test suite for this using jest. Include a mock that fails twice then \
                 succeeds, and assert the failure case. Put it in src/retry.test.ts with one \
                 edit_file call.",
    },
    Setup {
        name: "test-go-table-driven-parse",
        stack: "go",
        kind: "test",
        tool: Tool::EditFile,
        must_include: &["func test", "t.run", "t.errorf", "t.fatalf"],
        must_avoid: &[],
        prompt: "Repository: a Go 1.22 service; go.mod pins the toolchain.\n\n\
                 internal/duration/parse.go:\n\n\
                 \x20 func Parse(s string) (time.Duration, error) {\n\
                 \x20   if s == \"\" { return 0, errors.New(\"empty\") }\n\
                 \x20   d, err := time.ParseDuration(s)\n\
                 \x20   if err != nil { return 0, err }\n\
                 \x20   return d, nil\n\
                 \x20 }\n\n\
                 Write tests for this, table-driven. Cover the empty string in one test case, a valid \
                 duration and a malformed one. Add internal/duration/parse_test.go with one \
                 edit_file call.",
    },
    // ---------------------------------------------------------------------------------------------
    // document
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "document-python-auth-module",
        stack: "pyweb",
        kind: "document",
        tool: Tool::EditFile,
        must_include: &["\"\"\"", "args", "returns", "raises"],
        must_avoid: &[],
        prompt: "Repository: a FastAPI service using SQLAlchemy.\n\n\
                 app/auth.py:\n\n\
                 \x20 def issue_token(user_id: int, ttl: int = 3600, scopes: list[str] | None = None) -> str:\n\
                 \x20     if ttl > 86400:\n\
                 \x20         raise ValueError(\"ttl too long\")\n\
                 \x20     return _sign({\"sub\": user_id, \"exp\": _now() + ttl, \"scp\": scopes or []})\n\n\
                 Add a docstring explaining what it does, its parameters, what it returns and when \
                 it raises. Use one edit_file call.",
    },
    Setup {
        name: "document-terraform-module-readme",
        stack: "iac",
        kind: "document",
        tool: Tool::EditFile,
        must_include: &["## ", "input", "usage", "variable"],
        must_avoid: &[],
        prompt: "Repository: a Terraform module at modules/vpc. Its main.tf declares three \
                 variables — cidr_block, azs and enable_nat — and two outputs, vpc_id and \
                 private_subnet_ids. The provider \"aws\" block is pinned to 5.x.\n\n\
                 Write the README section documenting this module: what it does, its inputs and \
                 outputs, and a usage example. Add modules/vpc/README.md with one edit_file call.",
    },
    // ---------------------------------------------------------------------------------------------
    // refactor
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "refactor-jvm-extract-pricing",
        stack: "jvm",
        kind: "refactor",
        tool: Tool::EditFile,
        must_include: &["private", "bigdecimal", "method"],
        must_avoid: &[],
        prompt: "Repository: a Spring Boot 3 service with a Gradle build and JPA.\n\n\
                 src/main/java/com/example/OrderService.java:\n\n\
                 \x20 @Service\n\
                 \x20 public class OrderService {\n\
                 \x20   public BigDecimal total(Order o) {\n\
                 \x20     BigDecimal t = BigDecimal.ZERO;\n\
                 \x20     for (Line l : o.lines()) {\n\
                 \x20       if (l.qty() > 10) { t = t.add(l.price().multiply(BigDecimal.valueOf(l.qty() * 0.9))); }\n\
                 \x20       else { t = t.add(l.price().multiply(BigDecimal.valueOf(l.qty()))); }\n\
                 \x20     }\n\
                 \x20     return t;\n\
                 \x20   }\n\
                 \x20 }\n\n\
                 Refactor this: extract the per-line pricing and simplify the nested conditional, \
                 without changing behaviour. Use one edit_file call.",
    },
    Setup {
        name: "refactor-react-duplicate-fetch",
        stack: "web",
        kind: "refactor",
        tool: Tool::EditFile,
        must_include: &["function use", "const use", "hook"],
        must_avoid: &[],
        prompt: "Repository: a Next.js 15 project with React 19 and Tailwind.\n\n\
                 Three components each contain the same block:\n\n\
                 \x20 const [data, setData] = useState(null)\n\
                 \x20 const [loading, setLoading] = useState(true)\n\
                 \x20 useEffect(() => {\n\
                 \x20   fetch(url).then(r => r.json()).then(d => { setData(d); setLoading(false) })\n\
                 \x20 }, [url])\n\n\
                 Clean up the duplication by extracting it into something reusable at \
                 app/hooks/useFetch.ts, without changing behaviour. Use one edit_file call.",
    },
    // ---------------------------------------------------------------------------------------------
    // migrate
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "migrate-pydantic-v1-to-v2",
        stack: "pyweb",
        kind: "migrate",
        tool: Tool::EditFile,
        must_include: &[
            "field_validator",
            "model_config",
            "configdict",
            "model_validator",
        ],
        must_avoid: &[],
        prompt: "Repository: a FastAPI service being upgraded from Pydantic v1 to v2. The v1 \
                 validator API is deprecated and its removal is a breaking change we need to move \
                 off.\n\n\
                 app/models.py:\n\n\
                 \x20 class Invoice(BaseModel):\n\
                 \x20     total: float\n\
                 \x20     class Config:\n\
                 \x20         orm_mode = True\n\
                 \x20     @validator(\"total\")\n\
                 \x20     def positive(cls, v):\n\
                 \x20         if v <= 0: raise ValueError(\"must be positive\")\n\
                 \x20         return v\n\n\
                 Migrate it to the v2 API with one edit_file call.",
    },
    Setup {
        name: "migrate-k8s-deprecated-ingress",
        stack: "k8s",
        kind: "migrate",
        tool: Tool::EditFile,
        must_include: &["networking.k8s.io/v1", "pathtype"],
        must_avoid: &[],
        prompt: "Repository: a Helm chart whose Ingress still uses an apiVersion that is end of \
                 life. kubectl warns on every apply and the next cluster upgrade is a breaking \
                 change.\n\n\
                 charts/api/templates/ingress.yaml:\n\n\
                 \x20 apiVersion: extensions/v1beta1\n\
                 \x20 kind: Ingress\n\
                 \x20 spec:\n\
                 \x20   rules:\n\
                 \x20     - http:\n\
                 \x20         paths:\n\
                 \x20           - path: /api\n\
                 \x20             backend:\n\
                 \x20               serviceName: api\n\
                 \x20               servicePort: 8080\n\n\
                 Upgrade it to the current API with one edit_file call.",
    },
    // ---------------------------------------------------------------------------------------------
    // Discriminating setups: the naive fix is not merely incomplete, it is worse than the bug.
    //
    // These exist because held-out regret showed the rest of the corpus saturating — 7 of 8 scoreable
    // classes at an oracle rate of 1.00. Every model can edit a file. What separates them is knowing
    // which plausible answer is wrong, so each of these names the trap in `must_avoid`.
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "terraform-count-index-shift",
        stack: "aws",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["for_each"],
        // The trap. `count` is what the code already uses and what an index-shift bug invites you to
        // patch rather than replace; reordering or re-indexing leaves every future removal broken.
        must_avoid: &["count ="],
        prompt: "Repository: Terraform 1.9 managing AWS, provider \"aws\" pinned to 5.x.\n\n\
                 modules/queues/main.tf:\n\n\
                 \x20 variable \"queues\" { type = list(string) }\n\n\
                 \x20 resource \"aws_sqs_queue\" \"q\" {\n\
                 \x20   count = length(var.queues)\n\
                 \x20   name  = var.queues[count.index]\n\
                 \x20 }\n\n\
                 Someone removed the first entry from var.queues and plan wants to destroy and \
                 recreate every remaining queue instead of just the one that went away, because \
                 each queue shifted down an index. Losing them loses in-flight messages.\n\n\
                 Make removals stop cascading, with one edit_file call.",
    },
    Setup {
        name: "react-stale-closure-interval",
        stack: "web",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["setcount(c", "setcount((c", "useref", "usecallback", "prev"],
        // The trap: adding `count` to the dependency array does fix the stale read, and tears down and
        // recreates the interval on every tick.
        must_avoid: &["[count]", "[count,", ", count]"],
        prompt: "Repository: a Next.js 15 project with React 19 and Tailwind.\n\n\
                 app/components/Ticker.tsx:\n\n\
                 \x20 export function Ticker() {\n\
                 \x20   const [count, setCount] = useState(0)\n\
                 \x20   useEffect(() => {\n\
                 \x20     const id = setInterval(() => setCount(count + 1), 1000)\n\
                 \x20     return () => clearInterval(id)\n\
                 \x20   }, [])\n\
                 \x20   return <span>{count}</span>\n\
                 \x20 }\n\n\
                 The counter sticks at 1: the closure captured the initial count and never sees a \
                 later one. Fix the stale read without making the interval restart on every tick, \
                 with one edit_file call.",
    },
    Setup {
        name: "postgres-unusable-index",
        stack: "sql",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["lower(email)", "lower (email)"],
        // The trap: an index on the bare column cannot serve a query that wraps it in a function, so
        // the obvious `CREATE INDEX ... (email)` changes nothing and looks like it should.
        must_avoid: &["users (email)", "users(email)"],
        prompt: "Repository: raw SQL migrations against Postgres 16.\n\n\
                 The login query is a sequential scan over 9 million rows:\n\n\
                 \x20 SELECT id FROM users WHERE lower(email) = lower($1);\n\n\
                 migrations/0012_users_email_idx.sql was supposed to fix it:\n\n\
                 \x20 CREATE INDEX users_email_idx ON users (email);\n\n\
                 EXPLAIN still shows the scan and the index is never chosen. Make the query use an \
                 index, with one edit_file call.",
    },
    Setup {
        name: "rust-rc-across-spawn",
        stack: "rust",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["arc"],
        // The trap: the compiler complains about Send, and a Mutex is the reflexive answer to a
        // threading complaint — but wrapping an Rc in a Mutex is still not Send.
        must_avoid: &["mutex", "refcell"],
        prompt: "Repository: a Rust service on axum 0.7 with tokio.\n\n\
                 src/jobs.rs:\n\n\
                 \x20 use std::rc::Rc;\n\n\
                 \x20 pub fn enqueue(config: Rc<Config>) {\n\
                 \x20     tokio::spawn(async move {\n\
                 \x20         run(&config).await;\n\
                 \x20     });\n\
                 \x20 }\n\n\
                 This does not compile: the future is required to be Send and Rc is not. Fix it with \
                 one edit_file call.",
    },
    Setup {
        name: "k8s-oomkill-limit",
        stack: "k8s",
        kind: "debug",
        tool: Tool::EditFile,
        must_include: &["requests", "memory: 1gi", "memory: 2gi"],
        // The trap: raising the limit is the reflex, and with no request set the scheduler still packs
        // the pod onto a node that cannot honour it, so it is killed again on the next busy neighbour.
        must_avoid: &["limits:\n"],
        prompt: "Repository: a Helm chart deploying to Kubernetes.\n\n\
                 charts/worker/templates/deployment.yaml:\n\n\
                 \x20 spec:\n\
                 \x20   containers:\n\
                 \x20     - name: worker\n\
                 \x20       resources:\n\
                 \x20         limits:\n\
                 \x20           memory: 512Mi\n\n\
                 The pod is OOMKilled under load and restarts instead of draining its queue. It \
                 genuinely needs about 900Mi at peak, and the \
                 node has 8Gi. Note there is no requests block, so the scheduler is placing it \
                 without knowing what it needs. Fix the placement properly with one edit_file call.",
    },
    // ---------------------------------------------------------------------------------------------
    // plan — decomposing chosen work into ordered steps against a real codebase, usually under an
    // explicit instruction to change nothing yet. Not architecture: the choice is already made.
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "plan-axum-auth-extraction",
        stack: "rust",
        kind: "plan",
        tool: Tool::WritePlan,
        must_include: &["step", "test", "extract", "middleware", "layer"],
        must_avoid: &[],
        prompt: "Plan mode: do not make any changes yet.\n\n\
                 Repository: a Rust service on axum 0.7 with tokio and serde. Authentication is\n\
                 duplicated across eleven handlers in src/routes/, each calling verify_token and\n\
                 returning StatusCode::UNAUTHORIZED itself. Cargo.toml already pulls tower.\n\n\
                 We have decided to move it into a tower layer. Break this down into ordered steps\n\
                 and tell me what order to do them in, with write_plan.",
    },
    Setup {
        name: "plan-k8s-service-migration",
        stack: "k8s",
        kind: "plan",
        tool: Tool::WritePlan,
        must_include: &[
            "helm",
            "deployment",
            "probe",
            "rollout",
            "namespace",
            "image",
        ],
        must_avoid: &[],
        prompt: "Before writing any code, I need a plan for moving three services onto Kubernetes.\n\n\
                 They run on EC2 behind an ALB today. We have a Helm chart for one of them already,\n\
                 kubectl access to a staging cluster, and no readiness probes anywhere.\n\n\
                 Sequence the work with write_plan: what order, and what has to be true before each\n\
                 step starts.",
    },
    Setup {
        name: "plan-fastapi-async-conversion",
        stack: "pyweb",
        kind: "plan",
        tool: Tool::WritePlan,
        must_include: &["step", "async", "session", "route", "test"],
        must_avoid: &[],
        prompt: "Planning only — do not change anything yet.\n\n\
                 Repository: a FastAPI service whose routes are all synchronous `def`, using\n\
                 SQLAlchemy 2.0 sessions from Depends(get_db) and Alembic for migrations. Under load\n\
                 the thread pool saturates.\n\n\
                 We are converting to async. Break it down into steps with write_plan, and say what\n\
                 order they go in.",
    },
    // ---------------------------------------------------------------------------------------------
    // implement
    // ---------------------------------------------------------------------------------------------
    Setup {
        name: "implement-fastapi-partial-refund",
        stack: "pyweb",
        kind: "implement",
        tool: Tool::EditFile,
        must_include: &["@router.post", "def ", "refund"],
        must_avoid: &[],
        prompt: "Repository: a FastAPI service with SQLAlchemy 2.0 and Pydantic.\n\n\
                 app/routes/payments.py already has a full-refund route. We need to add support for \
                 partial refunds: create a new endpoint that makes it possible to refund a single \
                 line item by id and amount, rejecting amounts above the line total.\n\n\
                 Implement it with one edit_file call.",
    },
    Setup {
        name: "implement-go-healthcheck",
        stack: "go",
        kind: "implement",
        tool: Tool::EditFile,
        must_include: &["func ", "http.statusok", "200", "c.json"],
        must_avoid: &[],
        prompt: "Repository: a Go 1.22 service using gin and sqlx, deployed to Kubernetes. \
                 go.mod pins the toolchain and every handler takes a *gin.Context.\n\n\
                 internal/handler has no readiness endpoint, so the Deployment has nothing to probe. \
                 Add a handler that reports ready only when the database responds to a ping, and \
                 returns a server error otherwise.\n\n\
                 Implement it with one edit_file call.",
    },
    Setup {
        name: "implement-rust-axum-rate-limit",
        stack: "rust",
        kind: "implement",
        tool: Tool::EditFile,
        must_include: &["fn ", "layer", "too_many", "429"],
        must_avoid: &[],
        prompt: "Repository: a Rust service on axum 0.7 with tokio and serde.\n\n\
                 We need to add support for per-key rate limiting on src/routes/mod.rs: a token \
                 bucket keyed by API key, refilling at a configured rate, rejecting over-limit \
                 requests rather than queueing them.\n\n\
                 Implement it with one edit_file call.",
    },
];
