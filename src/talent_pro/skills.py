"""Canonical skill and synonym dictionary shared across ingestion, JD parsing, retrieval, and matching."""

from __future__ import annotations

import re
from collections.abc import Sequence

# Canonical Display Name -> all recognized lowercase/variant synonyms.
# Every canonical display name (lowercased) is also automatically registered as an alias.
SKILL_GROUPS: dict[str, tuple[str, ...]] = {
    # ------------------------------------------------------------------
    # Frontend & Web UI
    # ------------------------------------------------------------------
    "React": (
        "react",
        "reactjs",
        "react.js",
        "react js",
        "react-js",
        "react_js",
        "react 17",
        "react 18",
        "react 19",
        "react18",
    ),
    "React Native": (
        "react native",
        "react-native",
        "reactnative",
        "react_native",
    ),
    "Next.js": (
        "next.js",
        "nextjs",
        "next js",
        "next-js",
        "next_js",
        "next",
    ),
    "Vue.js": (
        "vue.js",
        "vuejs",
        "vue js",
        "vue-js",
        "vue_js",
        "vue",
        "vue 2",
        "vue 3",
        "vue2",
        "vue3",
    ),
    "Nuxt.js": (
        "nuxt.js",
        "nuxtjs",
        "nuxt js",
        "nuxt-js",
        "nuxt",
    ),
    "Angular": (
        "angular",
        "angularjs",
        "angular.js",
        "angular js",
        "angular-js",
        "angular 2+",
        "angular2+",
    ),
    "Svelte": (
        "svelte",
        "sveltejs",
        "svelte.js",
        "svelte js",
    ),
    "SvelteKit": (
        "sveltekit",
        "svelte kit",
        "svelte-kit",
    ),
    "Redux": (
        "redux",
        "reduxjs",
        "redux.js",
        "redux js",
        "redux toolkit",
        "redux-toolkit",
        "react-redux",
        "react redux",
    ),
    "Zustand": ("zustand",),
    "React Query": (
        "react query",
        "react-query",
        "tanstack query",
        "tanstack-query",
    ),
    "HTML": (
        "html",
        "html5",
        "html 5",
        "hypertext markup language",
    ),
    "CSS": (
        "css",
        "css3",
        "css 3",
        "cascading style sheets",
    ),
    "Sass": ("sass", "scss"),
    "Tailwind CSS": (
        "tailwind",
        "tailwind css",
        "tailwindcss",
        "tailwind-css",
    ),
    "Bootstrap": ("bootstrap", "bootstrap 4", "bootstrap 5", "bootstrap5"),
    "Material UI": (
        "material ui",
        "material-ui",
        "mui",
        "materialui",
    ),
    "Chakra UI": ("chakra ui", "chakra-ui", "chakraui"),
    "Ant Design": ("ant design", "antd", "ant-design"),
    "Shadcn UI": ("shadcn", "shadcn/ui", "shadcn ui", "shadcn-ui"),
    "jQuery": ("jquery", "j query"),
    "Webpack": ("webpack",),
    "Vite": ("vite", "vitejs", "vite.js", "vite js"),
    "Babel": ("babel", "babeljs", "babel.js"),
    "Three.js": ("three.js", "threejs", "three js"),
    "D3.js": ("d3.js", "d3js", "d3 js", "d3"),
    "Chart.js": ("chart.js", "chartjs", "chart js"),
    "Electron": ("electron", "electron.js", "electronjs", "electron js"),
    "WebSockets": ("websocket", "websockets", "web socket", "web sockets"),
    "Socket.IO": ("socket.io", "socketio", "socket io"),
    "WebAssembly": ("webassembly", "wasm"),
    "Astro": ("astro", "astrojs", "astro.js"),
    "Remix": ("remix", "remix.js", "remixjs"),
    "Backbone.js": ("backbone.js", "backbonejs", "backbone js", "backbone"),
    "Ember.js": ("ember.js", "emberjs", "ember js", "ember"),
    # ------------------------------------------------------------------
    # Programming & Query Languages
    # ------------------------------------------------------------------
    "Python": (
        "python",
        "python3",
        "python 3",
        "python2",
        "python 3.x",
        "py",
        "py3",
    ),
    "JavaScript": (
        "javascript",
        "java script",
        "js",
        "ecmascript",
        "es6",
        "es2015",
        "es2020",
        "es2022",
        "vanilla js",
        "vanilla javascript",
    ),
    "TypeScript": (
        "typescript",
        "type script",
        "ts",
    ),
    "Java": (
        "java",
        "core java",
        "java 8",
        "java 11",
        "java 17",
        "java 21",
        "j2ee",
        "jakarta ee",
        "jdk",
    ),
    "C": (
        "c",
        "c language",
        "c programming",
        "ansi c",
    ),
    "C++": (
        "c++",
        "cpp",
        "c plus plus",
        "c++11",
        "c++14",
        "c++17",
        "c++20",
    ),
    "C#": (
        "c#",
        "csharp",
        "c sharp",
        "c-sharp",
    ),
    ".NET": (
        ".net",
        "dotnet",
        "dot net",
        ".net core",
        "dotnet core",
        ".net framework",
    ),
    "ASP.NET": (
        "asp.net",
        "aspnet",
        "asp net",
        "asp.net core",
        "asp.net mvc",
    ),
    "Go": (
        "go",
        "golang",
        "go lang",
        "go programming",
    ),
    "Rust": (
        "rust",
        "rustlang",
        "rust lang",
        "rust-lang",
    ),
    "Ruby": ("ruby",),
    "PHP": ("php", "php7", "php8"),
    "Swift": ("swift",),
    "SwiftUI": ("swiftui", "swift ui"),
    "Kotlin": ("kotlin",),
    "Scala": ("scala",),
    "R": ("r", "r programming", "r language", "rstudio"),
    "MATLAB": ("matlab",),
    "Julia": ("julia",),
    "Perl": ("perl",),
    "Dart": ("dart",),
    "Elixir": ("elixir",),
    "Haskell": ("haskell",),
    "Clojure": ("clojure",),
    "Erlang": ("erlang",),
    "Lua": ("lua",),
    "Groovy": ("groovy",),
    "Solidity": ("solidity",),
    "Shell Scripting": (
        "bash",
        "shell",
        "shell scripting",
        "sh",
        "zsh",
        "powershell",
        "pwsh",
    ),
    "SQL": (
        "sql",
        "structured query language",
        "t-sql",
        "tsql",
        "pl/sql",
        "plsql",
    ),
    "GraphQL": ("graphql", "graph ql"),
    # ------------------------------------------------------------------
    # Backend Frameworks, ORMs & APIs
    # ------------------------------------------------------------------
    "Node.js": (
        "node.js",
        "nodejs",
        "node js",
        "node-js",
        "node_js",
        "node",
    ),
    "Express": (
        "express",
        "expressjs",
        "express.js",
        "express js",
        "express-js",
        "express_js",
    ),
    "NestJS": (
        "nestjs",
        "nest.js",
        "nest js",
        "nest-js",
        "nest",
    ),
    "Fastify": ("fastify",),
    "FastAPI": ("fastapi", "fast api", "fast-api"),
    "Django": (
        "django",
        "django rest framework",
        "drf",
    ),
    "Flask": ("flask",),
    "Tornado": ("tornado",),
    "Spring Boot": (
        "spring boot",
        "springboot",
        "spring-boot",
        "spring",
        "spring framework",
        "spring mvc",
        "spring cloud",
        "spring data",
    ),
    "Hibernate": ("hibernate", "jpa"),
    "Ruby on Rails": ("ruby on rails", "rails", "ror"),
    "Laravel": ("laravel",),
    "Symfony": ("symfony",),
    "Gin": ("gin", "gin framework", "gin-gonic"),
    "Fiber": ("fiber", "gofiber"),
    "Deno": ("deno", "deno.js", "denojs"),
    "Bun": ("bun", "bun.js", "bunjs"),
    "REST API": (
        "rest api",
        "rest apis",
        "restful api",
        "restful apis",
        "restful",
        "rest-api",
        "rest_api",
        "rest",
        "restful web services",
        "rest services",
    ),
    "gRPC": ("grpc", "g-rpc"),
    "Protobuf": ("protobuf", "protocol buffers"),
    "Microservices": (
        "microservices",
        "microservice",
        "microservice architecture",
        "microservices architecture",
    ),
    "SQLAlchemy": ("sqlalchemy", "sql alchemy"),
    "Pydantic": ("pydantic",),
    "Prisma": ("prisma", "prisma orm"),
    "TypeORM": ("typeorm", "type orm"),
    "Sequelize": ("sequelize",),
    "Mongoose": ("mongoose",),
    "Celery": ("celery",),
    "Swagger": ("swagger", "openapi", "open api"),
    "tRPC": ("trpc",),
    # ------------------------------------------------------------------
    # Mobile Development
    # ------------------------------------------------------------------
    "Android": ("android", "android sdk", "android studio", "jetpack compose"),
    "iOS": ("ios", "ios sdk", "xcode", "uikit"),
    "Flutter": ("flutter",),
    "Ionic": ("ionic",),
    "Xamarin": ("xamarin",),
    # ------------------------------------------------------------------
    # Databases, Vector Stores & Caching
    # ------------------------------------------------------------------
    "PostgreSQL": (
        "postgresql",
        "postgres",
        "psql",
        "postgre sql",
        "pg",
    ),
    "MySQL": ("mysql", "my sql"),
    "MariaDB": ("mariadb", "maria db"),
    "SQLite": ("sqlite", "sqlite3"),
    "MongoDB": ("mongodb", "mongo", "mongo db"),
    "Redis": ("redis", "redis cache"),
    "Elasticsearch": ("elasticsearch", "elastic search"),
    "ELK Stack": ("elk", "elk stack"),
    "Cassandra": ("cassandra", "apache cassandra"),
    "DynamoDB": ("dynamodb", "dynamo db", "aws dynamodb"),
    "Firebase": ("firebase", "firestore", "cloud firestore"),
    "Supabase": ("supabase",),
    "Oracle DB": ("oracle", "oracle db", "oracle database", "oracledb"),
    "SQL Server": (
        "sql server",
        "mssql",
        "ms sql",
        "ms sql server",
        "microsoft sql server",
    ),
    "Neo4j": ("neo4j",),
    "ClickHouse": ("clickhouse", "click house"),
    "Snowflake": ("snowflake",),
    "BigQuery": ("bigquery", "big query", "google bigquery"),
    "Redshift": ("redshift", "aws redshift", "amazon redshift"),
    "DuckDB": ("duckdb", "duck db"),
    "Milvus": ("milvus",),
    "Zilliz": ("zilliz", "zilliz cloud"),
    "Qdrant": ("qdrant",),
    "Pinecone": ("pinecone",),
    "ChromaDB": ("chroma", "chromadb", "chroma db"),
    "Weaviate": ("weaviate",),
    "FAISS": ("faiss",),
    "pgvector": ("pgvector",),
    # ------------------------------------------------------------------
    # Cloud, DevOps & Infrastructure
    # ------------------------------------------------------------------
    "AWS": ("aws", "amazon web services", "amazon aws"),
    "AWS EC2": ("aws ec2", "amazon ec2", "ec2"),
    "AWS S3": ("aws s3", "amazon s3", "s3"),
    "AWS Lambda": ("aws lambda", "amazon lambda"),
    "AWS ECS": ("aws ecs", "ecs"),
    "AWS EKS": ("aws eks", "eks"),
    "AWS RDS": ("aws rds", "rds"),
    "Azure": ("azure", "microsoft azure", "ms azure", "azure cloud"),
    "Azure DevOps": ("azure devops", "ado"),
    "GCP": ("gcp", "google cloud", "google cloud platform"),
    "Docker": (
        "docker",
        "dockerfile",
        "docker compose",
        "docker-compose",
        "containerization",
    ),
    "Kubernetes": ("kubernetes", "k8s", "kube", "kubectl"),
    "Helm": ("helm", "helm charts"),
    "Terraform": ("terraform", "infrastructure as code", "iac"),
    "Ansible": ("ansible",),
    "Puppet": ("puppet",),
    "Chef": ("chef",),
    "Jenkins": ("jenkins",),
    "GitHub Actions": ("github actions", "gh actions", "github-actions"),
    "GitLab CI": ("gitlab ci", "gitlab ci/cd", "gitlab-ci"),
    "CircleCI": ("circleci", "circle ci"),
    "ArgoCD": ("argocd", "argo cd", "argo-cd"),
    "CI/CD": (
        "ci/cd",
        "cicd",
        "ci cd",
        "ci-cd",
        "ci/cd pipelines",
        "ci/cd pipeline",
        "continuous integration",
        "continuous deployment",
        "continuous delivery",
    ),
    "Git": ("git",),
    "GitHub": ("github", "git hub"),
    "GitLab": ("gitlab", "git lab"),
    "Bitbucket": ("bitbucket",),
    "Linux": ("linux", "ubuntu", "centos", "debian", "rhel", "red hat"),
    "Unix": ("unix",),
    "Nginx": ("nginx",),
    "Apache HTTP": ("apache", "apache http", "apache server"),
    "Prometheus": ("prometheus",),
    "Grafana": ("grafana",),
    "Datadog": ("datadog", "data dog"),
    "Splunk": ("splunk",),
    "New Relic": ("new relic", "newrelic"),
    "Sentry": ("sentry",),
    "Cloudflare": ("cloudflare",),
    "Vercel": ("vercel",),
    "Netlify": ("netlify",),
    "Heroku": ("heroku",),
    "DigitalOcean": ("digitalocean", "digital ocean"),
    "Serverless": ("serverless", "serverless framework"),
    # ------------------------------------------------------------------
    # Data Engineering, Streaming & BI
    # ------------------------------------------------------------------
    "Kafka": ("kafka", "apache kafka"),
    "RabbitMQ": ("rabbitmq", "rabbit mq"),
    "Airflow": ("airflow", "apache airflow"),
    "Spark": ("spark", "apache spark"),
    "PySpark": ("pyspark", "py spark"),
    "Databricks": ("databricks",),
    "dbt": ("dbt", "data build tool"),
    "ETL": (
        "etl",
        "elt",
        "etl pipelines",
        "etl pipeline",
        "data pipelines",
        "data pipeline",
    ),
    "Hadoop": ("hadoop", "apache hadoop", "hdfs"),
    "Hive": ("hive", "apache hive"),
    "Flink": ("flink", "apache flink"),
    "Apache Beam": ("apache beam", "dataflow"),
    "pandas": ("pandas",),
    "NumPy": ("numpy", "num py"),
    "SciPy": ("scipy",),
    "Polars": ("polars",),
    "Matplotlib": ("matplotlib",),
    "Seaborn": ("seaborn",),
    "Plotly": ("plotly",),
    "Power BI": ("power bi", "powerbi", "power-bi", "ms power bi"),
    "Tableau": ("tableau",),
    "Looker": ("looker", "looker studio"),
    "Microsoft Excel": ("excel", "ms excel", "microsoft excel"),
    "Data Warehousing": ("data warehouse", "data warehousing", "dwh"),
    # ------------------------------------------------------------------
    # AI, ML, NLP, Computer Vision & GenAI / LLMs
    # ------------------------------------------------------------------
    "Machine Learning": ("machine learning", "ml"),
    "Deep Learning": ("deep learning", "dl", "neural networks", "neural network"),
    "PyTorch": ("pytorch", "py torch", "torch"),
    "TensorFlow": ("tensorflow", "tensor flow"),
    "Keras": ("keras",),
    "scikit-learn": ("scikit-learn", "scikitlearn", "scikit learn", "sklearn"),
    "XGBoost": ("xgboost", "xg boost"),
    "LightGBM": ("lightgbm", "light gbm"),
    "CatBoost": ("catboost",),
    "OpenCV": ("opencv", "open cv", "cv2"),
    "Computer Vision": ("computer vision",),
    "NLP": ("nlp", "natural language processing"),
    "LLM": ("llm", "llms", "large language model", "large language models"),
    "Generative AI": ("generative ai", "genai", "gen ai", "gen-ai"),
    "RAG": (
        "rag",
        "retrieval augmented generation",
        "retrieval-augmented generation",
    ),
    "LangChain": ("langchain", "lang chain", "lang-chain"),
    "LangGraph": ("langgraph", "lang graph", "lang-graph"),
    "LlamaIndex": ("llamaindex", "llama index", "llama-index", "gpt index"),
    "Hugging Face": ("huggingface", "hugging face"),
    "Transformers": ("transformers", "huggingface transformers"),
    "OpenAI": ("openai", "open ai", "openai api", "gpt-4", "gpt4", "chatgpt api"),
    "Vertex AI": ("vertex ai", "vertexai", "google vertex ai"),
    "AWS SageMaker": ("sagemaker", "aws sagemaker"),
    "Prompt Engineering": ("prompt engineering", "prompting"),
    "Fine-tuning": ("fine-tuning", "fine tuning", "finetuning", "lora", "qlora", "peft"),
    "MLOps": ("mlops", "ml ops", "ml-ops"),
    "MLflow": ("mlflow", "ml flow"),
    "Weights & Biases": ("weights & biases", "weights and biases", "wandb"),
    "vLLM": ("vllm",),
    "Ollama": ("ollama",),
    "Groq": ("groq",),
    "Vector Databases": (
        "vector database",
        "vector databases",
        "vector db",
        "vectordb",
        "vector store",
    ),
    "Embeddings": ("embeddings", "text embeddings", "vector embeddings"),
    "NLTK": ("nltk",),
    "spaCy": ("spacy",),
    # ------------------------------------------------------------------
    # Testing, QA & Methodologies
    # ------------------------------------------------------------------
    "pytest": ("pytest", "py.test"),
    "unittest": ("unittest",),
    "Jest": ("jest", "jestjs"),
    "Vitest": ("vitest",),
    "Mocha": ("mocha",),
    "Chai": ("chai",),
    "Cypress": ("cypress", "cypress.io"),
    "Playwright": ("playwright",),
    "Selenium": ("selenium", "selenium webdriver"),
    "Puppeteer": ("puppeteer",),
    "JUnit": ("junit", "junit5"),
    "Postman": ("postman",),
    "TDD": ("tdd", "test driven development", "test-driven development"),
    "Agile": ("agile",),
    "Scrum": ("scrum",),
    "Kanban": ("kanban",),
    "Jira": ("jira",),
    # ------------------------------------------------------------------
    # Security, Auth & Design
    # ------------------------------------------------------------------
    "OAuth": ("oauth", "oauth2", "oauth 2.0", "oidc", "openid connect"),
    "JWT": ("jwt", "json web token", "json web tokens"),
    "SSO": ("sso", "single sign-on", "single sign on", "saml"),
    "OWASP": ("owasp",),
    "Figma": ("figma",),
    "UI/UX": (
        "ui/ux",
        "ui ux",
        "ux/ui",
        "ui",
        "ux",
        "user experience",
        "user interface",
        "ui design",
        "ux design",
        "ui/ux design",
    ),
    "UX Research": (
        "ux research",
        "user research",
        "usability testing",
        "usability audits",
        "user interviews",
    ),
    "Design Systems": (
        "design systems",
        "design system",
        "component library",
    ),
    "Wireframing": ("wireframing", "wireframe", "wireframes"),
    "Prototyping": ("prototyping", "prototype", "prototypes", "interactive prototypes"),
    # ------------------------------------------------------------------
    # Product Management, Analytics & Architecture
    # ------------------------------------------------------------------
    "Product Management": (
        "product management",
        "product manager",
        "pm",
        "product strategy",
        "product roadmap",
        "roadmapping",
        "prd",
        "product discovery",
        "user stories",
        "stakeholder management",
    ),
    "Mind Mapping": ("mind mapping", "mind map", "mind maps", "mindmap", "mindmaps"),
    "KPI Trees": ("kpi trees", "kpi tree", "metrics tree", "north star metric", "kpi", "kpis", "okr", "okrs"),
    "System Design": (
        "system design",
        "system designs",
        "high-level system design",
        "high-level system designs",
        "high level system design",
        "high level system designs",
        "hld",
        "low-level design",
        "low level design",
        "lld",
    ),
    "Funnel Analysis": (
        "funnel analysis",
        "funnel analytics",
        "conversion funnel",
        "funnel reporting",
        "funnel optimization",
        "cohort analysis",
        "a/b testing",
        "ab testing",
    ),
    "Product Analytics": (
        "product analytics",
        "mixpanel",
        "amplitude",
        "google analytics",
        "ga4",
        "posthog",
        "hotjar",
    ),
    "Project Management": ("project management", "confluence", "notion", "asana", "trello", "linear"),
}

# Short tokens or common English words that are valid in explicit skill lists
# (via canonicalize_skill) but too noisy for raw free-text regex extraction.
SKIP_HEURISTIC_ALIASES: frozenset[str] = frozenset(
    {
        "ado",
        "apache",
        "astro",
        "backbone",
        "bun",
        "c",
        "chef",
        "d3",
        "dl",
        "ember",
        "excel",
        "fiber",
        "gin",
        "go",
        "ionic",
        "js",
        "nest",
        "next",
        "node",
        "oracle",
        "pg",
        "pm",
        "puppet",
        "py",
        "r",
        "rest",
        "ror",
        "sh",
        "shell",
        "spring",
        "torch",
        "ts",
    }
)


def _norm_key(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _build_lookup_tables() -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, str],
    dict[str, tuple[str, ...]],
]:
    alias_to_display: dict[str, str] = {}
    alias_to_lower: dict[str, str] = {}
    canon_to_display: dict[str, str] = {}
    canon_to_aliases: dict[str, tuple[str, ...]] = {}

    for display, raw_aliases in SKILL_GROUPS.items():
        canon_lower = _norm_key(display)
        canon_to_display[canon_lower] = display

        collected: list[str] = [canon_lower]
        seen_local: set[str] = {canon_lower}
        for raw in raw_aliases:
            alias = _norm_key(raw)
            if not alias:
                continue
            if alias not in seen_local:
                seen_local.add(alias)
                collected.append(alias)

        for alias in collected:
            if alias in alias_to_display and alias_to_display[alias] != display:
                raise ValueError(
                    f"Duplicate skill alias '{alias}' mapped to both "
                    f"'{alias_to_display[alias]}' and '{display}'."
                )
            alias_to_display[alias] = display
            alias_to_lower[alias] = canon_lower

        canon_to_aliases[canon_lower] = tuple(collected)

    return alias_to_display, alias_to_lower, canon_to_display, canon_to_aliases


SKILL_ALIASES, SKILL_ALIAS_MAP, CANONICAL_DISPLAY, CANONICAL_ALIASES = _build_lookup_tables()

_COMPILED_SKILL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (
        re.compile(
            rf"(?<![A-Za-z0-9_+#.]){re.escape(alias)}(?![A-Za-z0-9_+#]|\.[A-Za-z0-9])",
            re.IGNORECASE,
        ),
        canonical_display,
    )
    for alias, canonical_display in sorted(
        SKILL_ALIASES.items(),
        key=lambda item: (-len(item[0]), item[0]),
    )
    if alias not in SKIP_HEURISTIC_ALIASES
)

_JS_VARIANT_RE = re.compile(r"^([a-z0-9][a-z0-9_-]{1,})(?:[\s._-]*js)$")


def _lookup_alias(norm: str) -> str | None:
    if norm in SKILL_ALIASES:
        return SKILL_ALIASES[norm]

    # Try collapsing separators (e.g. "react-js" / "react_js" / "scikitlearn")
    spaced = re.sub(r"[-_]+", " ", norm).strip()
    if spaced in SKILL_ALIASES:
        return SKILL_ALIASES[spaced]

    compact = re.sub(r"[\s._-]+", "", norm)
    if compact in SKILL_ALIASES:
        return SKILL_ALIASES[compact]

    # Normalize arbitrary "<framework> js" / "<framework>.js" / "<framework>js" if known
    js_match = _JS_VARIANT_RE.match(norm)
    if js_match:
        stem = js_match.group(1)
        if stem != "java":
            for candidate in (f"{stem}.js", stem):
                if candidate in SKILL_ALIASES:
                    return SKILL_ALIASES[candidate]

    return None


def canonicalize_skill_display(skill: str) -> str:
    """Return canonical display name for a skill/synonym, or cleaned input if unknown."""
    cleaned = re.sub(r"\s+", " ", str(skill).strip())
    if not cleaned:
        return ""
    matched = _lookup_alias(cleaned.lower())
    return matched if matched is not None else cleaned


def canonicalize_skill(skill: str) -> str:
    """Return lowercase canonical skill identifier for filtering and overlap matching."""
    display = canonicalize_skill_display(skill)
    return display.lower()


def get_skill_aliases(skill: str) -> tuple[str, ...]:
    """Return all known lowercase synonyms for a skill (including itself)."""
    canon = canonicalize_skill(skill)
    if not canon:
        return ()
    aliases = CANONICAL_ALIASES.get(canon)
    if aliases:
        return aliases
    return (canon,)


def dedupe_and_canonicalize_skills(
    raw_skills: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Deduplicate and canonicalize raw skills into (lowercase_tuple, display_tuple)."""
    norm_out: list[str] = []
    disp_out: list[str] = []
    seen: set[str] = set()
    for item in raw_skills:
        display = canonicalize_skill_display(str(item))
        norm = display.lower()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        norm_out.append(norm)
        disp_out.append(display)
    return tuple(norm_out), tuple(disp_out)


def extract_skills_from_text(text: str) -> list[str]:
    """Extract canonical skill display names from raw resume or JD text in order of appearance."""
    if not text:
        return []

    raw_matches: list[tuple[int, int, str]] = []
    for pattern, canonical_display in _COMPILED_SKILL_PATTERNS:
        for match in pattern.finditer(text):
            raw_matches.append((match.start(), match.end(), canonical_display))

    # Order by appearance in text, breaking ties at the same start offset by longest match.
    raw_matches.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[2]))

    found: list[str] = []
    seen: set[str] = set()
    accepted_spans: list[tuple[int, int]] = []

    for start, end, canonical_display in raw_matches:
        if any(s <= start and end <= e for s, e in accepted_spans):
            continue
        accepted_spans.append((start, end))
        key = canonical_display.lower()
        if key not in seen:
            seen.add(key)
            found.append(canonical_display)

    return found


__all__ = [
    "CANONICAL_ALIASES",
    "CANONICAL_DISPLAY",
    "SKILL_ALIASES",
    "SKILL_ALIAS_MAP",
    "SKILL_GROUPS",
    "SKIP_HEURISTIC_ALIASES",
    "canonicalize_skill",
    "canonicalize_skill_display",
    "dedupe_and_canonicalize_skills",
    "extract_skills_from_text",
    "get_skill_aliases",
]
