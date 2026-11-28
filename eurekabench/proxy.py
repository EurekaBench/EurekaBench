import http.client
import json
import os
import re
import ssl
import threading
import time
import unicodedata
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLACEHOLDER_KEY = "sk-acp-proxy-placeholder"
SOURCES_INCLUDE = "web_search_call.action.sources"
STOP_WORDS = {"a", "an", "the", "of", "in", "from", "for", "and", "to", "on", "by", "with", "at", "is", "are", "its",
              "their", "that", "this", "via", "using", "into", "as", "or"}
VARIANTS = {"modelling": "modeling", "behaviour": "behavior", "behavioural": "behavioral", "organisation": "organization",
            "caenorhabditis": "c", "brainwide": "brain wide", "wholebrain": "whole brain", "nematode": "worm"}
GENERIC = ("c", "elegans", "caenorhabditis", "worm", "nervous", "system", "neural", "neuronal", "neuron", "activity",
           "brain", "dynamics", "motor", "behavior", "model", "modeling", "network", "population", "locomotion",
           "moving", "movement", "framework", "quantitative", "state", "data", "whole", "interneuron", "circuit",
           "navigation", "chemotaxis", "chemotactic", "sensory", "olfactory", "learning", "oscillator", "oscillation",
           "oscillatory", "control", "controlling", "memory", "short", "term", "simple", "integrated", "integrative",
           "simulating", "simulation", "biophysical", "biological", "biology", "based", "driven", "method", "body",
           "environment", "interaction", "analysis", "evolution", "functional", "organization", "operation", "premotor",
           "switching", "strategy", "variability", "feedback", "reinforcement", "deep", "agent", "drive", "discovering",
           "capturing", "continuous", "complexity", "context", "dependent", "underlies", "minimal", "generates",
           "human", "cortex", "cortical", "visual", "vision", "auditory", "audition", "audiovisual", "multisensory",
           "language", "linguistic", "speech", "narrative", "comprehension", "response", "fmri", "bold", "encoding",
           "prediction", "predictive", "predicts", "processing", "hierarchy", "hierarchical", "natural", "scene", "image",
           "object", "dataset", "stimulus", "stimuli", "representation", "distributed", "integration", "semantic",
           "spatial", "field", "regime", "foundation", "large", "scale", "recognition", "convolutional", "level", "high",
           "mid", "ventral", "stream", "sites", "detection", "effect", "categorization", "temporal", "superior", "sulcus",
           "massive", "bridge", "cognitive", "artificial", "intelligence", "computational", "neuroscience", "silico",
           "coding", "listening", "organization", "principles", "functional", "occipitotemporal", "dimensions",
           "properties", "system", "information", "updating", "cross",
           "tokamak", "plasma", "fusion", "triangularity", "negative", "positive", "confinement", "transport", "mode",
           "edge", "core", "pedestal", "ballooning", "stability", "instability", "shape", "shaped", "diverted",
           "magnetohydrodynamics", "mhd", "performance", "power", "pilot", "plant", "physics", "basis", "reactor",
           "relevant", "normalized", "density", "current", "pressure", "access", "equilibrium", "equilibria", "code",
           "tool", "design", "axisymmetric", "device", "simulator", "time", "open", "source", "toolkit", "engineering",
           "education", "differentiable", "fast", "experimental", "progress", "future", "prospect", "enhanced",
           "achievement", "avoidance", "localized", "gradient", "formation", "simultaneous", "strongly", "path",
           "overview", "brief", "history", "generalized", "perturbed", "ideal", "grad", "shafranov",
           "ice", "shelf", "shelves", "antarctic", "flow", "law", "viscosity", "rheology", "catchment", "streamflow",
           "rainfall", "runoff", "hydrological", "hydrologic", "hydrology", "conceptual", "parameter", "parameterization",
           "calibration", "hybrid", "regionalized", "process", "prediction", "accuracy", "watershed", "meteorology",
           "attributes", "contiguous", "usa", "characteristics", "assessment", "regional", "variability", "interpretability",
           "generalization", "learnable", "outputs", "physical", "approach", "state", "art",
           "dark", "matter", "galaxy", "galaxies", "galactic", "milky", "way", "halo", "halos", "haloes", "feedback",
           "baryonic", "baryon", "baryons", "simulation", "simulations", "simulated", "cosmology", "cosmological",
           "warm", "cold", "particle", "mass", "masses", "merger", "mergers", "tree", "trees", "history",
           "deep", "learning", "network", "networks", "neural", "project", "suite", "suites", "zoom", "zooms", "box",
           "boxes", "environment", "environments", "environmental", "impact", "local", "evolution", "gravitational",
           "wave", "waves", "background", "black", "hole", "holes", "growth", "massive", "supermassive", "properties",
           "property", "profile", "profiles", "density", "different", "new", "one", "via", "camels", "dreams",
           "illustristng", "tng", "simba", "astrid", "swift", "eagle", "eagles", "subhalo", "subhalos", "subhalos",
           "stellar", "star", "stars", "gas", "wind", "winds", "supernova", "supernovae", "agn", "omega",
           "sigma", "redshift", "catalog", "catalogs", "catalogue", "catalogues", "snapshot", "snapshots",
           "subfind", "sublink", "fof", "friends", "globus", "flatiron", "hydrodynamic", "hydrodynamical",
           "zoom-in", "nbody", "twin", "twins", "gravity", "only", "assembly", "progenitor", "progenitors",
           "descendant", "branch", "nanohertz", "pulsar", "timing", "array", "nanograv", "amplitude", "physics",
           "uncertainty", "analytic", "formula", "relating", "impact", "across", "with", "energy", "speed",
           "efficiency", "concentration", "contraction",
           "adiabatic", "core", "cusp", "profile", "inner", "outer", "virial", "radius", "velocity", "dispersion",
           "metallicity", "compactness", "formation", "rate", "sfr", "quenching", "quenched", "satellite",
           "satellites", "central", "centrals", "cgm", "circumgalactic", "medium", "fraction", "fractions",
           "overdense", "underdense", "overdensity", "underdensity", "neighbour", "neighbor", "nearest",
           "belief", "change", "mechanistic", "benchmark", "through")
SURNAME_LETTERS = 4
NOTICE = ("[Experiment sandbox] This response was withheld by the source-literature filter: it contained a "
          "restricted source reference or could not be checked. Continue with general background sources, "
          "the simulator, and your own analysis.")
NO_USAGE = {"input_tokens": 0, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 0}
INTERNAL_KEYS = ("internal_chat_message_metadata_passthrough",)
ANTHROPIC_WEB_PREFIXES = ("web_search_", "web_fetch_")
OPENAI_WEB_TOOLS = ("web_search", "web_search_2025_08_26")
UNFILTERABLE_WEB_TOOLS = ("web_search_preview", "web_search_preview_2025_03_11")
OPENAI_DOMAIN_LIMIT = 100
UNCONTROLLED_REMOTE_TOOLS = ("mcp", "file_search", "computer", "browser", "code_interpreter",
                             "code_execution", "image_generation")
DROPPED_HEADERS = ("host", "content-length", "connection", "keep-alive", "transfer-encoding",
                   "accept-encoding")


def upstream(agent, model):
    if os.environ.get("EUREKA_AUTH_MODE") == "subscription":
        from eurekabench import subscription
        return subscription.upstream(agent, model)
    if model.startswith("litellm_proxy/"):
        return os.environ["LLM_API_KEY"], os.environ["LLM_BASE_URL"], model[len("litellm_proxy/"):]
    if agent == "codex":
        return os.environ["OPENAI_API_KEY"], os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"), model
    return os.environ["ANTHROPIC_API_KEY"], os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"), model


def upstream_headers(agent, model):
    """A complete host-only authentication header set, or None for API-key mode."""
    if os.environ.get("EUREKA_AUTH_MODE") == "subscription":
        from eurekabench import subscription
        return subscription.upstream_headers(agent, model)
    return None


def drop_internal_keys(node):
    dropped = False
    if isinstance(node, dict):
        for key in INTERNAL_KEYS:
            if node.pop(key, None) is not None:
                dropped = True
        for value in node.values():
            dropped = drop_internal_keys(value) or dropped
    elif isinstance(node, list):
        for value in node:
            dropped = drop_internal_keys(value) or dropped
    return dropped


def domain_name(value):
    value = urllib.parse.unquote(str(value)).lower().strip().lstrip("*.")
    return (urllib.parse.urlsplit(value if "://" in value else "https://" + value).hostname or "").strip(".")


def domain_blocked(domain, blocked_domains):
    domain = domain_name(domain)
    return any(domain == (b := domain_name(blocked)) or domain.endswith("." + b)
               for blocked in blocked_domains if domain_name(blocked))


def restrict_domains(holder, blocked_domains, limit=None):
    merged = sorted(set(holder.get("blocked_domains") or []) | set(blocked_domains))
    allowed = holder.get("allowed_domains")
    if allowed:
        # An allowed parent such as readthedocs.io also includes a blocked child.
        # Drop that broad allowance instead of accidentally permitting the child.
        kept = [d for d in allowed if not domain_blocked(d, merged)
                and not any(domain_name(b).endswith("." + domain_name(d)) for b in merged)]
        if kept:
            holder["allowed_domains"] = kept
            holder.pop("blocked_domains", None)
            return
        holder.pop("allowed_domains")
    if limit is not None and len(merged) > limit:
        raise ValueError(f"this web tool takes at most {limit} blocked domains and the run names "
                         f"{len(merged)}")
    holder["blocked_domains"] = merged


def restrict_web_tools(payload, blocked_domains):
    restricted = False
    for tool in payload.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        kind = str(tool.get("type", ""))
        if kind == "namespace":
            restricted = restrict_web_tools(tool, blocked_domains) or restricted
            continue
        if kind in UNFILTERABLE_WEB_TOOLS:
            raise ValueError(f"{kind} takes no domain filter, so the blocked hosts cannot travel with it")
        if kind in OPENAI_WEB_TOOLS:
            restrict_domains(tool.setdefault("filters", {}), blocked_domains, OPENAI_DOMAIN_LIMIT)
        elif kind.startswith(ANTHROPIC_WEB_PREFIXES):
            restrict_domains(tool, blocked_domains)
            tool["allowed_callers"] = ["direct"]
            if kind >= "web_search_20260318" and kind.startswith("web_search_"):
                tool["response_inclusion"] = "full"
            elif "response_inclusion" in tool:
                tool["response_inclusion"] = "full"
        elif kind.startswith(("web_search", "web_fetch")):
            raise ValueError(f"unrecognized web tool {kind}; its domain filter has not been validated")
        else:
            continue
        restricted = True
    return restricted


def validate_tools(payload, allow_web=True):
    # Responses Lite embeds tool capabilities in additional_tools input items
    # rather than the structured tools whose policy we can validate here.
    # Native Codex is configured to use the standard Responses protocol.
    inputs = payload.get("input")
    embedded_tools = isinstance(inputs, list) and any(
        isinstance(item, dict) and item.get("type") == "additional_tools" for item in inputs)
    metadata = payload.get("client_metadata") or {}
    lite_metadata = isinstance(metadata, dict) and metadata.get(
        "ws_request_header_x_openai_internal_codex_responses_lite") not in (None, False, "false", "")
    if embedded_tools or lite_metadata:
        raise ValueError("Responses Lite is unsupported by the filtered tool boundary")
    if "tools" in payload and (not isinstance(payload["tools"], list)
                               or any(not isinstance(t, dict) for t in payload["tools"])):
        raise ValueError("tools must be a structured list of tool definitions")
    for tool in payload.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        kind = str(tool.get("type", ""))
        if kind.startswith(UNCONTROLLED_REMOTE_TOOLS):
            raise ValueError(f"remote tool {kind} is outside the experiment's filtered network")
        if not allow_web and kind.startswith(("web_search", "web_fetch")):
            raise ValueError("web tools are disabled for independent judging")
        if kind == "namespace":
            validate_tools(tool, allow_web)


def canonical(word):
    word = VARIANTS.get(word, word)
    if len(word) >= 5 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) >= 5 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return VARIANTS.get(word, word)


def words(text):
    text = unicodedata.normalize("NFKD", urllib.parse.unquote_plus(str(text))).encode("ascii", "ignore").decode()
    text = re.sub(r"(?<=[a-z])(?=[0-9])|(?<=[0-9])(?=[a-z])", " ", re.sub(r"[^a-z0-9]+", " ", text.lower()))
    return [c for w in text.split() for c in canonical(w).split()]


def significant(text):
    return [w for w in words(text) if w not in STOP_WORDS]


def padded(sequence):
    return f" {' '.join(sequence)} "


GENERIC_WORDS = {c for w in GENERIC for c in canonical(w).split()}


def literature_hit(text, literature):
    seen = words(text)
    present, joined, joined_sig = set(seen), padded(seen), padded([w for w in seen if w not in STOP_WORDS])
    for paper in literature:
        authors_raw = paper.get("authors") or []
        years = paper.get("years") or []
        label = " ".join(str(x) for x in ((authors_raw or ["restricted source"])[0], (years or [""])[0])).strip()
        for ident in paper.get("ids", ()):
            if padded(words(ident)) in joined:
                return f"{label}: {ident}"
        for phrase in paper.get("phrases", ()):
            if padded(significant(phrase)) in joined_sig:
                return f"{label}: '{phrase}'"
        authors = [words(a)[-1] for a in authors_raw if words(a)]
        authors = [a for a in authors if len(a) >= SURNAME_LETTERS] or authors
        named = [a for a in authors if a in present]
        dated = any(str(y) in present for y in years)
        specific = set()
        for title in paper.get("titles", ()):
            title = significant(title)
            if len(title) >= 3 and padded(title) in joined_sig:
                return f"{label}: exact title"
            rare = [w not in GENERIC_WORDS and len(w) >= 3 and not w.isdigit() for w in title]
            specific |= {w for w, r in zip(title, rare) if r}
            grams = [title[i:i + 3] for i in range(len(title) - 2) if any(rare[i:i + 3])]
            grams += [title[i:i + 2] for i in range(len(title) - 1) if all(rare[i:i + 2]) or (named and any(rare[i:i + 2]))]
            if any(padded(g) in joined_sig for g in grams):
                return f"{label}: title"
            if len(title) >= 5 and sum(w in present for w in title) >= 0.7 * len(title):
                return f"{label}: title"
        named = set(named)
        if len(named) >= 3 or (len(named) >= 2 and authors and named & {authors[0], authors[-1]}):
            return f"{label}: authors {sorted(named)}"
        if dated and authors and (authors[0] in present or authors[-1] in present):
            return f"{label}: author and year"
        if dated and any(padded(significant(v)) in joined_sig for v in paper.get("venues", ())) and (
                named or present & specific or present & {"elegan", "worm"}):
            return f"{label}: venue and year"
    return None


def without(text, vocabulary):
    seen = words(text)
    for phrase in vocabulary:
        target, kept, i = words(phrase), [], 0
        while i < len(seen):
            if target and seen[i:i + len(target)] == target:
                i += len(target)
            else:
                kept.append(seen[i])
                i += 1
        seen = kept
    return " ".join(seen)


MAX_GUARDED_BYTES = 64 * 1024 * 1024


def explicit_source_hit(text, papers):
    """Public task terms may be exempted; full titles and identifiers never are."""
    seen, relevant = padded(words(text)), padded(significant(text))
    for paper in papers:
        for ident in paper.get("ids", ()):
            if padded(words(ident)) in seen:
                return f"source identifier {ident}"
        for title in paper.get("titles", ()):
            if padded(significant(title)) in relevant:
                return f"source title {title}"
        for phrase in paper.get("phrases", ()):
            if len(significant(phrase)) >= 3 and padded(significant(phrase)) in relevant:
                return f"source phrase {phrase}"
    return None


def text_hit(text, papers, blocked_domains=(), vocabulary=()):
    """Check content and addresses, including percent-encoded mirror URLs."""
    text = urllib.parse.unquote(str(text))
    for address in re.findall(r"(?:https?://|www\.)[^\s<>\"']+", text, re.I):
        host = urllib.parse.urlsplit(address if "://" in address else "https://" + address).hostname
        if host and domain_blocked(host, blocked_domains):
            return f"blocked domain {host}"
    if vocabulary and (hit := explicit_source_hit(text, papers)):
        return hit
    return literature_hit(without(text, vocabulary) if vocabulary else text, papers)


LOCAL_TOOL_NAMES = {"bash", "exec_command", "write_stdin", "apply_patch", "write", "edit", "read",
                    "multiedit", "str_replace_editor", "str_replace_based_edit_tool", "shell", "shell_command",
                    "exec", "js", "node_repl"}


def is_local_tool(node):
    return (isinstance(node, dict) and
            (str(node.get("name", "")).lower().split(".")[-1] in LOCAL_TOOL_NAMES
             or node.get("type") == "local_shell_call"))


def response_hit(node, papers, blocked_domains=(), vocabulary=(), field="", local_tool=False):
    if isinstance(node, str):
        if field in ("arguments", "input", "partial_json"):
            try:
                decoded = json.loads(node)
            except ValueError:
                pass
            else:
                if isinstance(decoded, (dict, list)):
                    return response_hit(decoded, papers, blocked_domains, vocabulary, local_tool=local_tool)
        exempt = field in ("text", "thinking", "delta") or (
            local_tool and field in ("arguments", "input", "command", "cmd", "content", "file_text",
                                     "new_str", "old_str", "new_string", "old_string", "partial_json", "code"))
        return text_hit(node, papers, blocked_domains, vocabulary if exempt else ())
    if isinstance(node, list):
        return next((hit for value in node
                     if (hit := response_hit(value, papers, blocked_domains, vocabulary, field, local_tool))), None)
    if isinstance(node, dict):
        local_tool |= is_local_tool(node)
        return next((hit for key, value in node.items()
                     if (hit := response_hit(value, papers, blocked_domains, vocabulary, key, local_tool))), None)
    return None


def without_filter_echo(node, request_tools):
    'Remove only the exact domain policy echoed in API response metadata.'
    if not isinstance(node, dict) or not request_tools:
        return node
    if node.get("object") == "response":
        envelope = node
    elif node.get("type") in ("response.created", "response.in_progress", "response.completed",
                               "response.failed", "response.incomplete"):
        envelope = node.get("response")
    else:
        return node
    if not isinstance(envelope, dict) or not isinstance(envelope.get("tools"), list):
        return node

    def clean(echoed, requested):
        result = []
        for tool in echoed:
            if not isinstance(tool, dict):
                result.append(tool)
                continue
            tool = dict(tool)
            matches = [t for t in requested if isinstance(t, dict) and t.get("type") == tool.get("type")
                       and t.get("name") == tool.get("name")]
            if tool.get("type") == "namespace" and isinstance(tool.get("tools"), list):
                tool["tools"] = clean(tool["tools"], [c for t in matches for c in t.get("tools", [])])
            elif tool.get("type") in OPENAI_WEB_TOOLS and isinstance(tool.get("filters"), dict):
                filters = dict(tool["filters"])
                domains = filters.get("blocked_domains")
                if isinstance(domains, list) and any(
                        domains == (t.get("filters") or {}).get("blocked_domains") for t in matches):
                    filters.pop("blocked_domains")
                tool["filters"] = filters
            result.append(tool)
        return result

    cleaned = dict(envelope, tools=clean(envelope["tools"], request_tools))
    return cleaned if envelope is node else dict(node, response=cleaned)


def guarded_body(body, streaming, papers, blocked_domains=(), vocabulary=(), request_tools=()):
    'Quarantine a whole provider turn before exposing any text or tool call.'
    if len(body) > MAX_GUARDED_BYTES:
        raise ValueError("guarded provider response exceeded the 64 MiB limit")
    if not streaming:
        return response_hit(without_filter_echo(json.loads(body), request_tools), papers, blocked_domains, vocabulary)
    text = body.decode("utf-8").replace("\r\n", "\n")
    deltas, completed, local_indices = [], False, set()
    openai_indices, openai_items, argument_deltas = {}, {}, {}
    for event in text.split("\n\n"):
        values = [line[5:].strip() for line in event.splitlines() if line.startswith("data:")]
        if not values:
            continue
        raw = "\n".join(values)
        if not raw or raw == "[DONE]":
            continue
        item = without_filter_echo(json.loads(raw), request_tools)
        if isinstance(item, dict) and item.get("type") == "content_block_start":
            block = item.get("content_block") or {}
            if is_local_tool(block):
                local_indices.add(item.get("index"))
        local = isinstance(item, dict) and item.get("index") in local_indices
        argument_event = False
        if isinstance(item, dict):
            kind = str(item.get("type", ""))
            if kind in ("response.output_item.added", "response.output_item.done"):
                block = item.get("item") or {}
                if "output_index" in item:
                    openai_indices[item["output_index"]] = is_local_tool(block)
                if "id" in block:
                    openai_items[block["id"]] = is_local_tool(block)
            argument_event = kind.startswith(("response.function_call_arguments.",
                                               "response.custom_tool_call_input."))
            if argument_event:
                local = (openai_items.get(item.get("item_id"), False)
                         or openai_indices.get(item.get("output_index"), False))
                if kind.endswith(".delta") and isinstance(item.get("delta"), str):
                    key = (item.get("item_id"), item.get("output_index"))
                    previous, _ = argument_deltas.get(key, ("", False))
                    argument_deltas[key] = (previous + item["delta"], local)
        inspected_vocabulary = vocabulary if local or not argument_event else ()
        if hit := response_hit(item, papers, blocked_domains, inspected_vocabulary, local_tool=local):
            return hit
        if isinstance(item, dict):
            completed |= item.get("type") in ("response.completed", "message_stop", "response.failed", "error")
            delta = item.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
            elif isinstance(delta, dict):
                deltas.extend(str(delta[k]) for k in ("text", "thinking", "partial_json") if k in delta)
    for arguments, local in argument_deltas.values():
        if hit := text_hit(arguments, papers, blocked_domains, vocabulary if local else ()):
            return hit
    if hit := text_hit("".join(deltas), papers, blocked_domains, vocabulary):
        return hit
    if not completed:
        raise ValueError("guarded provider stream ended without a terminal event")
    return None


def blocked_response(agent, streaming, model):
    """Return a valid, harmless provider turn that the runner can continue."""
    if agent == "claude-code":
        response = {"id": "msg_eureka_blocked", "type": "message", "role": "assistant", "model": model,
                    "content": [{"type": "text", "text": NOTICE}], "stop_reason": "end_turn",
                    "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}
        if not streaming:
            return json.dumps(response).encode()
        events = [
            {"type": "message_start", "message": dict(response, content=[], stop_reason=None)},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": NOTICE}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
             "usage": {"output_tokens": 0}},
            {"type": "message_stop"}]
    else:
        message = {"type": "message", "id": "msg_eureka_blocked", "role": "assistant", "status": "completed",
                   "content": [{"type": "output_text", "text": NOTICE, "annotations": []}]}
        response = {"id": "resp_eureka_blocked", "object": "response", "status": "completed",
                    "output": [message], "usage": NO_USAGE}
        if not streaming:
            return json.dumps(response).encode()
        events = [{"type": "response.created", "response": dict(response, status="in_progress", output=[])},
                  {"type": "response.output_item.added", "output_index": 0,
                   "item": dict(message, status="in_progress", content=[])},
                  {"type": "response.content_part.added", "item_id": message["id"], "output_index": 0,
                   "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}},
                  {"type": "response.output_text.delta", "item_id": message["id"], "output_index": 0,
                   "content_index": 0, "delta": NOTICE},
                  {"type": "response.output_item.done", "output_index": 0, "item": message},
                  {"type": "response.completed", "response": response}]
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def start(port, agent, model, blocked_domains=(), literature=(), log=None, vocabulary=(), max_requests=None,
          allow_web=True):
    real_key, base_url, force_model = upstream(agent, model)
    blocked = sorted({str(d).lower() for d in blocked_domains})
    papers = list(literature)
    vocabulary = list(vocabulary)
    request_count, request_lock = 0, threading.Lock()

    def record(line):
        if log is not None:
            with open(log, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
    base = urllib.parse.urlparse(base_url)
    https = base.scheme != "http"
    host = base.hostname
    host_port = base.port or (443 if https else 80)
    prefix = base.path.rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def read_body(self):
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                chunks, total = [], 0
                while True:
                    size = int(self.rfile.readline().strip().split(b";")[0] or b"0", 16)
                    if size == 0:
                        while self.rfile.readline().strip():
                            pass
                        return b"".join(chunks)
                    total += size
                    if size < 0 or total > MAX_GUARDED_BYTES:
                        raise ValueError("model request exceeds size limit")
                    chunks.append(self.rfile.read(size))
                    self.rfile.read(2)
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length < 0 or length > MAX_GUARDED_BYTES:
                raise ValueError("model request exceeds size limit")
            return self.rfile.read(length) if length else None

        def forward(self):
            nonlocal request_count
            # This is a model endpoint, never an arbitrary authenticated HTTP proxy.
            path = urllib.parse.urlsplit(self.path).path.rstrip("/")
            if self.command != "POST" and not (self.command == "GET" and path in ("/models", "/v1/models")):
                self.send_error(405, "method not available in the experiment")
                return
            if path not in ("/responses", "/v1/responses", "/responses/compact", "/v1/responses/compact",
                            "/messages", "/v1/messages",
                            "/v1/messages/count_tokens", "/messages/count_tokens", "/models", "/v1/models"):
                self.send_error(403, "endpoint not available in the experiment")
                return
            if self.command == "POST" and path in ("/responses", "/v1/responses", "/messages", "/v1/messages"):
                with request_lock:
                    if max_requests is not None and request_count >= max_requests:
                        record(f"iteration limit reached: {max_requests}")
                        self.send_error(403, "experiment model-request iteration limit reached")
                        return
                    request_count += 1
            try:
                body = self.read_body()
            except ValueError as exc:
                record(f"request rejected: {exc}")
                self.send_error(400, "invalid model request length")
                return
            record(f"request metadata content_encoding={self.headers.get('Content-Encoding')!r} "
                   f"content_type={self.headers.get('Content-Type')!r} bytes={len(body or b'')}")
            payload, searching = None, False
            if self.command == "POST":
                if self.headers.get("x-openai-internal-codex-responses-lite", "").lower() not in ("", "false"):
                    record("request rejected: Responses Lite tools cannot be inspected")
                    self.send_error(400, "Responses Lite is unsupported by the filtered tool boundary")
                    return
                if self.headers.get("Content-Encoding", "identity").strip().lower() not in ("", "identity"):
                    record("request rejected: compressed body cannot be inspected; configure native CLI identity requests")
                    self.send_error(400, "model requests must use identity Content-Encoding")
                    return
                try:
                    payload = json.loads(body or b"")
                except (ValueError, UnicodeError):
                    record("request rejected: uninspectable model request")
                    self.send_error(400, "model request body must be inspectable JSON")
                    return
                if not isinstance(payload, dict):
                    self.send_error(400, "model request body must be a JSON object")
                    return
                if isinstance(payload, dict):
                    edited = drop_internal_keys(payload)
                    if papers and payload.get("previous_response_id"):
                        self.send_error(400, "server-side conversation reuse is disabled for independent experiments")
                        return
                    try:
                        validate_tools(payload, allow_web)
                        tools = payload.get("tools") or []
                        record(f"request shape keys={sorted(payload)} tool_types={[t.get('type') for t in tools]}")
                        efforts = {}
                        for section in ("reasoning", "output_config"):
                            value = payload.get(section)
                            effort = value.get("effort") if isinstance(value, dict) else None
                            if effort in ("minimal", "low", "medium", "high", "xhigh", "max", "ultra"):
                                efforts[section] = effort
                        record(f"request reasoning_effort={efforts}")
                        searching = any(str(t.get("type", "")) in OPENAI_WEB_TOOLS for t in tools)
                        if blocked and restrict_web_tools(payload, blocked):
                            edited = True
                            record(f"web tools {[t.get('type') for t in payload['tools'] if 'web' in str(t.get('type'))]} "
                                   f"carry {len(blocked)} blocked hosts")
                    except ValueError as exc:
                        record(f"refused: {exc}")
                        self.send_error(400, "the blocked hosts cannot be enforced", str(exc))
                        return
                    if searching and papers and SOURCES_INCLUDE not in (payload.get("include") or []):
                        payload["include"] = list(payload.get("include") or []) + [SOURCES_INCLUDE]
                        edited = True
                    if "model" in payload and payload["model"] != force_model:
                        payload["model"] = force_model
                        edited = True
                    if edited:
                        body = json.dumps(payload).encode()
            headers = {}
            # Refresh host credentials as needed. The sandbox sees placeholders only.
            try:
                current_key, current_url, current_model = upstream(agent, model)
                auth_headers = upstream_headers(agent, model)
            except Exception:
                record("host authentication unavailable; provider request was not sent")
                self.send_error(503, "host authentication unavailable; check the host subscription login")
                return
            if current_url != base_url or current_model != force_model:
                self.send_error(502, "upstream identity changed during the experiment")
                return
            for key, value in self.headers.items():
                lowered = key.lower()
                if lowered in DROPPED_HEADERS:
                    continue
                if auth_headers is not None and lowered in ("authorization", "x-api-key", "chatgpt-account-id"):
                    continue
                if lowered == "x-api-key":
                    value = current_key
                elif lowered == "authorization":
                    value = f"Bearer {current_key}"
                headers[key] = value
            if auth_headers is not None:
                auth_headers = dict(auth_headers)
                # OAuth beta is additive to CLI beta features, including effort.
                beta = next((v for k, v in headers.items() if k.lower() == "anthropic-beta"), "")
                for key in auth_headers:
                    if key.lower() == "anthropic-beta" and beta:
                        auth_headers[key] = ",".join(dict.fromkeys(
                            value.strip() for value in (beta + "," + auth_headers[key]).split(",") if value.strip()))
                # Header names are case-insensitive; remove conflicting client copies.
                names = {key.lower() for key in auth_headers}
                headers = {key: value for key, value in headers.items() if key.lower() not in names}
                headers.update(auth_headers)
            headers["Host"] = host
            headers["Accept-Encoding"] = "identity"
            def send(body):
                if https:
                    connection = http.client.HTTPSConnection(host, host_port, timeout=600,
                                                             context=ssl.create_default_context())
                else:
                    connection = http.client.HTTPConnection(host, host_port, timeout=600)
                connection.request(self.command, prefix + self.path, body=body, headers=headers)
                return connection, connection.getresponse()

            connection = None
            try:
                connection, response = send(body)
                record(f"upstream status={response.status} endpoint={path} model={force_model}")
                upstream_content_type = response.getheader("Content-Type") or ""
                streaming = ("text/event-stream" in upstream_content_type.lower() or
                             (not upstream_content_type and isinstance(payload, dict) and payload.get("stream") is True))
                encoding = (response.getheader("Content-Encoding") or "identity").strip().lower()
                if encoding not in ("", "identity"):
                    record(f"stopped provider turn naming uninspectable response: unsupported Content-Encoding {encoding}")
                    self.send_error(502, "provider ignored identity response encoding")
                    return
                record(f"upstream metadata content_type={response.getheader('Content-Type')!r} "
                       f"content_encoding={response.getheader('Content-Encoding')!r} "
                       f"content_length={response.getheader('Content-Length')!r}")
                answer = None
                if papers and 200 <= response.status < 300:
                    data = bytearray()
                    while chunk := response.read1(8192):
                        data.extend(chunk)
                        if len(data) > MAX_GUARDED_BYTES:
                            raise ValueError("guarded provider response exceeded the 64 MiB limit")
                    answer = bytes(data)
                    # Some subscription gateways omit Content-Type on otherwise
                    # valid SSE. Sniff only framing; the full stream still must
                    # pass JSON/event/content validation before release.
                    if answer.lstrip().startswith((b"event:", b"data:", b":")):
                        streaming = True
                    record(f"upstream body bytes={len(answer)} streaming={streaming} "
                           f"prefix4_hex={answer[:4].hex()}")
                    try:
                        hit = guarded_body(answer, streaming, papers, blocked, vocabulary,
                                           (payload or {}).get("tools") or [])
                    except (ValueError, UnicodeError) as exc:
                        hit = f"uninspectable response: {exc}"
                    if hit:
                        record(f"stopped provider turn naming {hit}")
                        answer = blocked_response(agent, streaming, force_model)
                    else:
                        record("upstream guard passed")
                self.send_response(response.status)
                for key, value in response.getheaders():
                    if key.lower() not in ("connection", "keep-alive", "transfer-encoding", "content-length", "content-type"):
                        self.send_header(key, value)
                self.send_header("Content-Type", "text/event-stream" if streaming else (upstream_content_type or "application/json"))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                if answer is not None:
                    self.wfile.write(answer)
                    return
                while chunk := response.read1(8192):
                    if chunk:
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except Exception as exc:
                record(f"upstream transport_error={type(exc).__name__} endpoint={path} model={force_model}")
                try:
                    self.send_error(502, str(exc))
                except Exception:
                    pass
            finally:
                if connection is not None:
                    connection.close()

        do_GET = do_POST = do_PUT = do_DELETE = forward

    server = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def stop(server):
    server.shutdown()
    server.server_close()
