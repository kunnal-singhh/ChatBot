from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-20b")


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}

# creating graph
graph=StateGraph(ChatState)
graph.add_node(chat_node)

graph.add_edge(START,"chat_node")
graph.add_edge("chat_node",END)


# Checkpointer
checkpointer = InMemorySaver()


chatBot=graph.compile(checkpointer=checkpointer)


 


