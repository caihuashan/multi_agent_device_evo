"""R2 and R3. Only a bounded query leaves the experiment via the configured search provider."""
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

from .common import digest, text

BRIDGE = Path(__file__).resolve().parents[2] / "modules" / "retrieval_search.mjs"
PRIVATE = re.compile(
    r"[/\\@:=\x00-\x1f]|(?:api[_ -]?key|password|bearer|token[_ -]?id|(?:sk|ghp)[_-]\w+|"
    r"\b[a-f0-9]{7,}\b|\b\w{30,}\b|\b(?:task|run|case|sample)[_ -]?\d+|"
    r"\.(?:csv|xlsx|json|py|txt|parquet|png|zip)\b|"
    r"scienceagentbench|spreadsheetbench|swe[-_ ]?bench|appworld)", re.I)
SPECIFIC = re.compile(r"\b(?:python|pandas|numpy|json|csv|excel|sqlite|pytest|matplotlib|openpyxl|"
                      r"javascript|postgres|django|linux|github|bash|xlsx|scipy|tensorflow)\b", re.I)


def configure(env, options=None):
    """Resolve a search-only process environment. Never infer a tool endpoint from the proposer."""
    options = options or {}
    dedicated = bool(options) or any(env.get("DSH_RETRIEVAL_SEARCH_" + key)
                                     for key in ("PROVIDER", "URL", "MODEL", "KEY_ENV", "API_KEY"))
    prefix = "DSH_RETRIEVAL_SEARCH_" if dedicated else "DSH_WEB_SEARCH_"

    def get(name):
        return options.get(name.lower()) or env.get(prefix + name)

    endpoint = get("URL")
    provider = get("PROVIDER") or ("http-json" if endpoint else None)
    if provider not in ("responses-web", "http-json", "mwmbl"):
        raise ValueError("R2/R3 require an independent search service. Set DSH_RETRIEVAL_SEARCH_URL "
                         "for HTTP JSON or DSH_RETRIEVAL_SEARCH_PROVIDER=mwmbl or responses-web.")
    if not endpoint and provider != "mwmbl":
        raise ValueError("R2/R3 require an explicit search URL. Set DSH_RETRIEVAL_SEARCH_URL "
                         "or --retrieval-search-url. The proposer is never a fallback.")
    if endpoint:
        parsed = urlsplit(endpoint)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.fragment or parsed.port == 0):
            raise ValueError("Expected HTTP(S) search URL without embedded credentials or fragment")
    key_env = get("KEY_ENV")
    key = env.get(key_env) if key_env else get("API_KEY")
    if key_env and not key:
        raise ValueError("Missing search key environment variable: " + key_env)
    model = get("MODEL") if provider == "responses-web" else None
    if provider == "responses-web" and not model:
        raise ValueError("Set DSH_RETRIEVAL_SEARCH_MODEL for the Responses search endpoint")
    # No summary, executor or proposer credentials in the subprocess, even for a shared origin.
    child = {k: env[k] for k in ("PATH", "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE", "SSL_CERT_DIR",
                                  "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "NODE_USE_ENV_PROXY",
                                  "DUALEVO_MODEL_RETRIES", "SAB_DEADLINE") if k in env}
    child["DSH_WEB_SEARCH_PROVIDER"] = provider
    if endpoint:
        child["DSH_WEB_SEARCH_URL"] = endpoint
    if model:
        child["DSH_WEB_SEARCH_MODEL"] = model
    if key and provider != "mwmbl":
        child["DSH_WEB_SEARCH_API_KEY"] = key
    config = dict(provider=provider, search_model=model, search_endpoint_sha256=digest(endpoint or provider))
    return child, config


def allowed(query, route, report):
    if not isinstance(query, str) or not 3 <= len(query.split()) <= 24 or len(query) > 180:
        return False
    if re.search(r"(?i)\b(?:secret|private|confidential|auth|key|user|account|patient|sample|case)[_ -]\w+", query):
        return False
    if PRIVATE.search(query) or not re.fullmatch(r"[\w .+#?(),'-]+", query):
        return False
    if route == "R2" and (SPECIFIC.search(query) or not re.fullmatch(r"[A-Za-z ,?'-]+", query)):
        return False
    forbidden = [report["c4"]["scope"]["domain"]]
    for r in report["overview"]:
        forbidden.extend((r["task_id"], r["run_id"]))
        if r.get("group") and re.search(r"[_/\d-]", str(r["group"])):
            forbidden.append(r["group"])
        # Reject copied task instructions even when a model omits the task number.
        words = (r.get("goal") or "").casefold().split()
        if any(" ".join(words[i:i+7]) in query.casefold() for i in range(len(words)-6)):
            return False
    return not any(re.search(r"(?<!\w)" + re.escape(str(v)) + r"(?!\w)", query, re.I)
                   for v in forbidden if v)


def search(route, query, report, env, cache):
    # Reject a query even if called independently of the round planner.
    if not allowed(query, route, report):
        return []
    query = " ".join(query.split())
    domain = report["c4"]["scope"]["domain"]
    task_ids = [r["task_id"] for r in report["overview"]]
    config = [env.get(k) for k in ("DSH_WEB_SEARCH_PROVIDER", "DSH_WEB_SEARCH_URL",
              "DSH_WEB_SEARCH_MODEL")]

    def execute():
        cache.audit["search_requests"][route] += 1
        request = dict(route=route, query=query, domain=domain, taskIds=task_ids)
        proc = subprocess.run(["node", str(BRIDGE)], input=json.dumps(request), env=env,
                              text=True, capture_output=True, check=True, timeout=38)
        return json.loads(proc.stdout)

    def validate(raw):
        if raw.get("rejected"):
            cache.audit["rejected_queries"] += 1
            return []
        results = []
        for row in raw["hits"][:5]:
            url = row["url"]
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or len(url) > 500:
                continue
            if not row.get("snippet", "").strip():
                continue
            results.append(dict(id=route + "_" + digest([query, url])[:14], route=route,
                                url=url, title=row.get("title", "")[:140], snippet=text(row["snippet"], 480)))
        return results

    return cache.get(["web/v1", config, route, query, domain, task_ids], execute, validate)


def page_key(url):
    """Group tracking variants and localized documents. Keep versions and content parameters."""
    from urllib.parse import parse_qsl
    parsed = urlsplit(url)
    host = parsed.netloc.casefold().removeprefix("www.")
    path = parsed.path.rstrip("/")
    if host.startswith("docs.") or host in {"learn.microsoft.com", "developer.mozilla.org"}:
        path = re.sub(r"^/[a-z]{2}(?:-[a-z]{2})?(?=/)", "", path, flags=re.I)
    params = tuple(sorted((k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                          if not k.lower().startswith("utm_")
                          and k.lower() not in {"lang", "locale", "hl", "gclid", "fbclid"}))
    return host, path, params


def distinct(hits, seen):
    """Keep the first original URL for citations, with one vote per page per problem."""
    result = []
    for hit in hits:
        key = page_key(hit["url"])
        if key not in seen:
            seen.add(key)
            result.append(hit)
    return result
