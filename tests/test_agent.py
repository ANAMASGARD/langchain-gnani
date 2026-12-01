from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from examples.voice_agent import build_agent


class OrderModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "order-fixture"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if isinstance(messages[-1], ToolMessage):
            response = AIMessage(content=messages[-1].content)
        else:
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "lookup1",
                        "name": "lookup_order_status",
                        "args": {"order_id": "42"},
                    }
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=response)])


def test_real_agent_uses_order_tool():
    result = build_agent(OrderModel()).invoke(
        {"messages": [HumanMessage(content="Check order 42")]}
    )
    assert any(isinstance(m, ToolMessage) for m in result["messages"])
    assert result["messages"][-1].text == "Order 42 is ready for pickup."
