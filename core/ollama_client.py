
import json
from collections.abc import Iterator

import requests

from config import (
    MODEL_MAX_TOKENS,
    MODEL_TEMPERATURE,
    OLLAMA_CHAT_ENDPOINT,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT,
)


class OllamaError(Exception):
    """Base exception for Ollama client errors."""


class OllamaConnectionError(OllamaError):
    """Raised when Ollama cannot be reached."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an invalid response."""


def _message_content(data, *, streaming=False):
    if not isinstance(data, dict):
        raise OllamaResponseError("Expected an Ollama response object.")
    if data.get("error"):
        raise OllamaResponseError(str(data["error"]))
    if streaming and "done" in data and not isinstance(data["done"], bool):
        raise OllamaResponseError("Invalid Ollama completion flag.")
    message = data.get("message", {} if streaming and data.get("done") else None)
    if not isinstance(message, dict):
        raise OllamaResponseError("Invalid Ollama message.")
    content = message.get("content", "" if streaming else None)
    if not isinstance(content, str):
        raise OllamaResponseError("Invalid Ollama message content.")
    return content


class OllamaClient:
    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        timeout: int = OLLAMA_TIMEOUT,
    ):
        self.model = model
        self.timeout = timeout
        self.session = requests.Session()

    def check_connection(self) -> bool:
        """Check whether the Ollama server is available."""
        try:
            response = self.session.get(
                OLLAMA_CHAT_ENDPOINT.replace("/api/chat", "/api/tags"),
                timeout=10,
            )
            response.raise_for_status()
            return True

        except requests.RequestException as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama: {exc}"
            ) from exc

    def chat(
        self,
        messages: list[dict],
        temperature: float = MODEL_TEMPERATURE,
        max_tokens: int = MODEL_MAX_TOKENS,
        think: bool = False,
    ) -> str:
        """Send a chat request and return the assistant response."""

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": think,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            response = self.session.post(
                OLLAMA_CHAT_ENDPOINT,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()

            return _message_content(response.json())

        except requests.Timeout as exc:
            raise OllamaConnectionError(
                "Ollama request timed out."
            ) from exc

        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                "Could not connect to Ollama."
            ) from exc

        except requests.HTTPError as exc:
            raise OllamaResponseError(
                f"Ollama returned an HTTP error: {exc.response.text}"
            ) from exc

        except (ValueError, json.JSONDecodeError) as exc:
            raise OllamaResponseError(
                "Ollama returned invalid JSON."
            ) from exc

        except requests.RequestException as exc:
            raise OllamaError(
                f"Ollama request failed: {exc}"
            ) from exc

    def chat_stream(
        self,
        messages: list[dict],
        temperature: float = MODEL_TEMPERATURE,
        max_tokens: int = MODEL_MAX_TOKENS,
        think: bool = False,
    ) -> Iterator[str]:
        """Stream assistant response chunks from Ollama."""

        for event in self.chat_stream_with_metrics(
            messages, temperature=temperature, max_tokens=max_tokens, think=think
        ):
            if event["type"] == "content":
                yield event["content"]

    def chat_stream_with_metrics(
        self,
        messages: list[dict],
        temperature: float = MODEL_TEMPERATURE,
        max_tokens: int = MODEL_MAX_TOKENS,
        think: bool = False,
    ) -> Iterator[dict]:
        """Stream response chunks and collect Ollama generation metrics."""

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": think,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            with self.session.post(
                OLLAMA_CHAT_ENDPOINT,
                json=payload,
                stream=True,
                timeout=self.timeout,
            ) as response:
                response.raise_for_status()

                for line in response.iter_lines(decode_unicode=False):
                    if not line:
                        continue

                    try:
                        data = json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        raise OllamaResponseError(
                            "Ollama returned an invalid streaming event."
                        ) from exc

                    content = _message_content(data, streaming=True)

                    if content:
                        yield {
                            "type": "content",
                            "content": content,
                        }

                    if data.get("done"):
                        yield {
                            "type": "metrics",
                            "eval_count": data.get("eval_count", 0),
                            "eval_duration": data.get("eval_duration", 0),
                            "total_duration": data.get("total_duration", 0),
                            "prompt_eval_count": data.get(
                                "prompt_eval_count", 0
                            ),
                            "done_reason": data.get("done_reason"),
                        }
                        return

                raise OllamaResponseError("Ollama closed the stream before completion.")

        except requests.Timeout as exc:
            raise OllamaConnectionError(
                "Ollama streaming request timed out."
            ) from exc

        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                "Could not connect to Ollama."
            ) from exc

        except requests.HTTPError as exc:
            raise OllamaResponseError(
                f"Ollama returned an HTTP error: {exc.response.text}"
            ) from exc

        except requests.RequestException as exc:
            raise OllamaError(
                f"Ollama streaming request failed: {exc}"
            ) from exc

    def close(self) -> None:
        """Close the HTTP session."""
        self.session.close()
