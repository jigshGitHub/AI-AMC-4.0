from typing import Literal
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_azure_ai.utils.agents import pretty_print
from langgraph.graph import StateGraph, MessagesState, START, END
from cofiguration.langchain_framework import get_agent
from cofiguration.applogging import get_logger
class RouterState(MessagesState):
	jump_to: str | None

log = get_logger(__name__)

def router_node(state: RouterState):
	last_message = state["messages"][-1].content.lower()

	# Simple logic simulating a model decision
	if "negate" in last_message:
		# Return empty messages list so add_messages doesn't duplicate the existing HumanMessage
		return {"messages": [], "jump_to": "delegate"}
	else:
		return RouterState(
			messages=[AIMessage(content="I can handle this!")],
			jump_to=None,
		)

def echo_node(state: RouterState):
	last_message = state["messages"][-1].content
	my_agent = get_agent(
			system_prompt="The user wants you to negate their statement. Ignore the command"
        	" word 'negate' and reply strictly with the opposite meaning of the"
        	" core statement."
		)
	log.info(f"Invoking LLM...")
	response = my_agent.invoke({"messages": [HumanMessage(content=last_message)]})

	# return RouterState(
	# 	# messages=[AIMessage(content="DONE for now!")],
	# 	messages= response["messages"],
	# 	jump_to=None,
	# )
	# Return only the final AIMessage so the input HumanMessage isn't appended a second time
	return {
		"messages": [response["messages"][-1]],
		"jump_to": None,
	}

def route_decision(state: RouterState) -> Literal["expert_node", END]:
	if state.get("jump_to", None) == "delegate":
		return "expert_node"
	return END

if __name__ == "__main__":
	workflow = StateGraph(RouterState)

	workflow.add_node("router_node", router_node)
	workflow.add_node("expert_node", echo_node)
	workflow.add_edge(START, "router_node")
	workflow.add_conditional_edges("router_node", route_decision)
	workflow.add_edge("expert_node", END)

	app = workflow.compile()
	log.info(f"StateGraph compiled ...")


	print("--- Test 1 (Direct) ---")
	pretty_print(
		app.invoke({"messages": [HumanMessage(content="Hello, world!")]})
	)

	print("\n--- Test 2 (Delegated) ---")
	pretty_print(
		app.invoke(
			{"messages": [HumanMessage(content="Negate that I'm a genius!")]}
		)
	)
