"""Optional explicit local Ollama adapter; benchmark defaults to a deterministic reader."""
import json
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request

from lab import prompt


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def generate(result, model, *, port=11434, num_ctx=8192):
    if not 1 <= port <= 65535 or num_ctx < 256:
        raise ValueError("Invalid local port or context window.")
    body = {
        "model": model, "messages": [{"role":"user", "content":prompt(result)}],
        "format":"json", "stream":False,
        "options":{"temperature":0, "seed":42, "num_ctx":num_ctx, "num_predict":160},
    }
    request = Request(f"http://127.0.0.1:{port}/api/chat",
                      data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    try:
        # Fixed loopback endpoint, ignore proxy settings and disallow redirects.
        with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=90) as response:
            data = json.loads(response.read(1_000_000))
        if data.get("done_reason") == "length":
            raise ValueError("Generation hit its output limit")
        value = json.loads(data["message"]["content"])
        allowed = {line["id"] for line in result["context"]}
        answer, citations = value["answer"], value["citations"]
        if not (answer is None or isinstance(answer, str) and answer.strip()):
            raise ValueError("Invalid answer")
        if not isinstance(citations, list) or not all(isinstance(s, str) and s in allowed for s in citations):
            raise ValueError("Citation outside assembled evidence")
        if answer is not None and not citations:
            raise ValueError("Answer lacks citations")
        return {"answer":answer, "citations":list(dict.fromkeys(citations)), "status":"model",
                "prompt_tokens":data.get("prompt_eval_count"),
                "completion_tokens":data.get("eval_count"),
                "model":data.get("model", model)}
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"answer":None, "citations":[], "status":"invalid-model-output", "error":str(exc)}
