from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from typing_extensions import Annotated

class State(TypedDict):
    query: str
    response: str


def apply(state:State):
    