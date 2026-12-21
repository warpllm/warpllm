"""One chat completion.

    OPENAI_API_KEY=sk-... python examples/quickstart.py

Model strings are `provider/model`. The prefix is required: the roster matches
the whole string, so a bare `gpt-6-luna` is rejected rather than guessed at.
"""

from warpllm import WarpLLM

client = WarpLLM()

completion = client.chat_completions(
    {
        "model": "openai/gpt-6-luna",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ],
    }
)

print(completion["choices"][0]["message"]["content"])
