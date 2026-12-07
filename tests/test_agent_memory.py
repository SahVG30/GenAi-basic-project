import unittest

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agent import create_math_agent


class ToolCompatibleFakeChatModel(FakeListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class AgentMemoryTests(unittest.TestCase):
    def test_same_thread_keeps_messages_between_invocations(self):
        agent = create_math_agent(
            ToolCompatibleFakeChatModel(responses=["Got it.", "You said 7."])
        )
        config = {"configurable": {"thread_id": "memory-test"}}

        agent.invoke(
            {"messages": [{"role": "user", "content": "Remember my favorite number is 7."}]},
            config=config,
        )
        agent.invoke(
            {"messages": [{"role": "user", "content": "What is my favorite number?"}]},
            config=config,
        )

        state = agent.get_state(config)
        self.assertEqual(
            [message.content for message in state.values["messages"]],
            [
                "Remember my favorite number is 7.",
                "Got it.",
                "What is my favorite number?",
                "You said 7.",
            ],
        )


if __name__ == "__main__":
    unittest.main()
