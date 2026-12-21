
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

            data = response.json()
            content = data.get("message", {}).get("content")

            if content is None:
                raise OllamaResponseError(
                    "Ollama response does not contain message content."
                )

            return content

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

                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue

                    if isinstance(line, bytes):
                        line = line.decode("utf-8")

                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise OllamaResponseError(
                            "Ollama returned an invalid streaming event."
                        ) from exc

                    if data.get("error"):
                        raise OllamaResponseError(data["error"])

                    content = data.get("message", {}).get("content", "")

                    if content:
                        yield content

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
