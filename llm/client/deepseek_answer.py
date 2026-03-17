import os

import httpx
from openai import OpenAI

from llm.utils.get_sys_prompt import get_similar_answer_prompt


def _build_client():
    api_key = os.getenv("DEEPSEEK_API_KEY", "write your api key here")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    # Some environments export ALL_PROXY=socks://... which httpx rejects.
    # We disable env proxies by default to avoid import-time/runtime crashes.
    trust_env = os.getenv("DEEPSEEK_TRUST_ENV_PROXY", "0") == "1"
    http_client = httpx.Client(trust_env=trust_env)

    return OpenAI(api_key=api_key, base_url=base_url, http_client=http_client)

def deepseek_respond(prompt):
    client = _build_client()
    system_prompts = get_similar_answer_prompt()
    msg = {
        "role": "user",
        "content": prompt
    }
    history = system_prompts + [msg]

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=history,
        stream=False
    )
    return response.choices[0].message.content

if __name__ == '__main__':
    deepseek_respond('dining table')