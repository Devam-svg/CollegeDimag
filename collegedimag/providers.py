"""Small OpenAI HTTP client; no framework hides the API request/response."""
import json
import os
import socket
import ssl
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ProviderError(RuntimeError):
    pass


def quota_advice(error):
    """Read only allowlisted error identifiers, never print the response body."""
    messages = {
        "insufficient_quota": "API quota exhausted (insufficient_quota). Check API billing, credits and usage limits; waiting alone will not fix this.",
        "credit_balance_exhausted": "API credits exhausted (credit_balance_exhausted). Check your API billing balance before retrying.",
        "organization_spend_limit_exceeded": "Organization spend limit reached (organization_spend_limit_exceeded). Review the organization limit before retrying.",
        "project_spend_limit_exceeded": "Project spend limit reached (project_spend_limit_exceeded). Review the project limit before retrying.",
        "api_key_spend_limit_exceeded": "API key spend limit reached (api_key_spend_limit_exceeded). Review the key limit before retrying.",
        "organization_usage_limit_exceeded": "Organization usage limit reached (organization_usage_limit_exceeded). Check your approved usage limit before retrying.",
        "rate_limit_exceeded": "Temporary rate limit (rate_limit_exceeded). Wait before retrying and reduce request frequency.",
        "slow_down": "Temporary rate limit (slow_down). Wait before retrying and reduce request frequency.",
    }
    try:
        body = json.loads(error.read(65536))
        details = body.get("error", {})
        if isinstance(details, dict):
            code, kind = details.get("code"), details.get("type")
            if isinstance(code, str) and code in messages:
                return messages[code]
            if kind == "insufficient_quota":
                return messages["insufficient_quota"]
            if kind == "rate_limit_error":
                return messages["rate_limit_exceeded"]
    except (ValueError, TypeError, AttributeError, OSError):
        pass
    return "Quota or rate limit reached. Check API billing and limits; the server did not provide a recognized error code."


class OpenAIProvider:
    provider_name = "openai"
    def __init__(self, api_key=None, embedding_model="text-embedding-3-small",
                 chat_model=None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.embedding_model = embedding_model
        self.chat_model = chat_model or os.environ.get("OPENAI_CHAT_MODEL", "gpt-6.1-sol")

    def _post(self, endpoint, payload):
        if not self.api_key:
            raise ProviderError("Set OPENAI_API_KEY in your Terminal before using the API.")
        request = Request(
            "https://api.openai.com/v1/" + endpoint,
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=120) as response:
                return json.load(response)
        except HTTPError as exc:
            # Never echo headers, keys or arbitrary server bodies into logs.
            advice = {401: "Check your API key.", 403: "Check model/project access."}
            if exc.code == 429:
                raise ProviderError("OpenAI HTTP 429. " + quota_advice(exc)) from None
            raise ProviderError(f"OpenAI HTTP {exc.code}. " + advice.get(
                exc.code, "Check the request/model configuration or try again later.")) from None
        except (URLError, TimeoutError, OSError) as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            # Classify locally; never display raw exception text, proxy URLs,
            # request headers, or response bodies that could contain secrets.
            if isinstance(reason, ssl.SSLCertVerificationError):
                detail = "TLS certificate verification failed. Check your Python certificate setup and network proxy."
            elif isinstance(reason, ssl.SSLError):
                detail = "TLS connection failed. Retry; if it persists, check your network or VPN/proxy."
            elif isinstance(reason, (TimeoutError, socket.timeout)):
                detail = "Request timed out. Retry on a stable connection."
            elif isinstance(reason, socket.gaierror):
                detail = "DNS lookup failed. Check your internet connection and DNS settings."
            elif isinstance(reason, ConnectionRefusedError):
                detail = "Connection refused. Check your firewall or proxy settings."
            elif isinstance(reason, ConnectionResetError):
                detail = "Connection reset. Retry; check your network or VPN/proxy if it persists."
            else:
                detail = "Network request failed. Check your connection and retry."
            raise ProviderError("OpenAI connection failed. " + detail) from None
        except (ValueError, UnicodeError):
            raise ProviderError("OpenAI returned an invalid JSON response.") from None

    def embed(self, texts):
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Embedding inputs must contain text")
        vectors = []
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            result = self._post("embeddings", {
                "model": self.embedding_model, "input": batch, "encoding_format": "float"})
            try:
                data = sorted(result["data"], key=lambda item: item["index"])
                if [item["index"] for item in data] != list(range(len(batch))):
                    raise ValueError
                vectors.extend(item["embedding"] for item in data)
            except (KeyError, TypeError, ValueError):
                raise ProviderError("OpenAI returned malformed embedding data") from None
        return vectors

    def generate(self, instructions, user_input, schema):
        result = self._post("responses", {
            "model": self.chat_model, "instructions": instructions,
            "input": user_input, "store": False, "max_output_tokens": 4096,
            "text": {"format": {"type": "json_schema", "name": "grounded_answer",
                                "strict": True, "schema": schema}}})
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise ProviderError("Answer was incomplete; retry or increase the output budget.")
        try:
            parts = [part["text"] for item in result["output"]
                     if item.get("type") == "message" for part in item.get("content", [])
                     if part.get("type") == "output_text"]
            if not parts:
                raise ValueError
            return json.loads("".join(parts))
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ProviderError("No valid structured answer was returned (possibly a refusal).") from None


class OllamaProvider:
    """Local-only Ollama HTTP API; never forwards OpenAI credentials."""
    provider_name = "ollama"

    def __init__(self, embedding_model="embeddinggemma", chat_model=None):
        self.embedding_model = embedding_model
        self.chat_model = chat_model or os.environ.get("OLLAMA_CHAT_MODEL", "gemma3:4b")
        for model in (self.embedding_model, self.chat_model):
            if not model or ":cloud" in model or "-cloud" in model or "://" in model:
                raise ValueError("Choose a local Ollama model, not a cloud model")

    def _post(self, endpoint, payload):
        request = Request("http://127.0.0.1:11434/api/" + endpoint,
                          data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=300) as response:
                return json.load(response)
        except HTTPError as exc:
            advice = {404: "Model not installed. Follow the local setup instructions in README.md.",
                      400: "Invalid request or context too long; try a shorter question/chunk.",
                      500: "Model execution failed. Check the Ollama log and available memory."}
            raise ProviderError(f"Ollama HTTP {exc.code}. " + advice.get(
                exc.code, "Check the Ollama server log.")) from None
        except (URLError, TimeoutError, OSError):
            raise ProviderError("Cannot reach local Ollama or request timed out. Start it using scripts/start_ollama.sh and retry.") from None
        except (ValueError, UnicodeError):
            raise ProviderError("Ollama returned invalid JSON") from None

    def embed(self, texts):
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Embedding inputs must contain text")
        vectors = []
        for start in range(0, len(texts), 16):
            batch = texts[start:start + 16]
            result = self._post("embed", {"model": self.embedding_model,
                "input": batch, "truncate": False, "keep_alive": "0"})
            embeddings = result.get("embeddings") if isinstance(result, dict) else None
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise ProviderError("Ollama returned malformed embedding data")
            from .retrieval import validate_vector
            try:
                for vector in embeddings:
                    validate_vector(vector)
            except ValueError:
                raise ProviderError("Ollama returned an invalid embedding vector") from None
            vectors.extend(embeddings)
        return vectors

    def generate(self, instructions, user_input, schema):
        result = self._post("chat", {"model": self.chat_model, "stream": False,
            "messages": [{"role": "system", "content": instructions},
                         {"role": "user", "content": user_input}],
            "format": schema, "options": {"temperature": 0, "num_ctx": 8192,
                                           "num_predict": 2048}, "keep_alive": "5m"})
        if not isinstance(result, dict) or result.get("done") is not True or result.get("done_reason") == "length":
            raise ProviderError("Local answer was incomplete; shorten the question or retrieve fewer chunks")
        try:
            return json.loads(result["message"]["content"])
        except (KeyError, TypeError, ValueError):
            raise ProviderError("Ollama returned no valid structured answer") from None
