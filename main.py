from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langchain_groq import ChatGroq

load_dotenv()

# llm = init_chat_model(
#     "anthropic:claude-3-5-sonnet-latest"
# )

llm = ChatGroq(model="llama3-70b-8192")



class State(TypedDict):
    messages: Annotated[list, add_messages]

graph_builder = StateGraph(State)

# to make a node
def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

# in order to use the node we need to register in our graph
graph_builder.add_node("chatbot" , chatbot)
graph_builder.add_edge(START , "chatbot")
graph_builder.add_edge( "chatbot", END)

graph = graph_builder.compile()

user_input = input("Enter a message: ")
state = graph.invoke({"messages": [{"role": "user", "content":user_input }]})

print(state["messages"][-1].content)


