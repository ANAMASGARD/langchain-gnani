"""Run a file-to-file LangChain voice agent with an application-selected chat model."""

import argparse
import os
from pathlib import Path

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool

from langchain_gnani import GnaniSTT, GnaniTTS


@tool
def lookup_order_status(order_id: str) -> str:
    """Look up the shipping status of an order by its number."""
    if order_id.strip().lstrip("#") == "42":
        return "Order 42 is ready for pickup."
    return "No matching order was found."


def build_agent(model=None):
    if model is None:
        name = os.getenv("VOICE_CHAT_MODEL")
        if not name:
            raise ValueError(
                "Set VOICE_CHAT_MODEL to a provider:model with tool calling"
            )
        model = init_chat_model(name)
    return create_agent(
        model,
        tools=[lookup_order_status],
        system_prompt=(
            "You are a voice assistant. Reply briefly in the user's language. "
            "For order questions, use lookup_order_status. Use 42 if no order number was given. "
            "Speak only the answer. Omit markdown and internal reasoning."
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("answer", type=Path)
    args = parser.parse_args()
    agent = build_agent()
    text = GnaniSTT(model="prisma-v3.0", language_code="indic-auto").invoke(
        args.recording
    )
    if not text.strip():
        parser.exit(1, "No speech detected.\n")
    response = agent.invoke({"messages": [{"role": "user", "content": text}]})
    answer = response["messages"][-1].text
    audio = GnaniTTS(model="timbre-v3.0", voice="Shivani", language="auto").invoke(
        answer
    )
    args.answer.write_bytes(audio)
    print(text, answer, str(args.answer), sep="\n")


if __name__ == "__main__":
    main()
