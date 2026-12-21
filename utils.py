import json

import requests


def call_llama(model, prompt, stream=False, think=False):
    url = "http://localhost:11434/api/generate"

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "think": think,
    })
    headers = {"Content-Type": "application/json"}
    response = requests.post(url, data=payload, headers=headers)
    if response.status_code == 200:
        return response.json()
    else:
        raise requests.HTTPError(
            f"Request failed with status code {response.status_code}: "
            f"{response.text}",
            response=response,
        )
