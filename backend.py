import os
import json
from dotenv import load_dotenv
import certifi

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import TypedDict, Annotated,Any
# used for state of the graph
import operator
# used so that output comes as list not replacing the first input
import uuid
# used for unique id generation

import psycopg
# used for connecting to postgres database
from psycopg.rows import dict_row

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Send, Command , interrupt

from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from tools.flight_tool import search_flights
from tools.tavily_tool import tavily_search

def get_postgres_connection():
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL environment variable is not set.")
    
    if "sslmode" not in database_url:
        database_url += "?sslmode=require"

    return database_url

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

llm = ChatGroq(api_key=GROQ_API_KEY, model="openai/gpt-oss-120b", temperature=0.7)
#  Initialize the ChatGroq model with the API key and model name

# graph state management

class TravelState(TypedDict):
    messages : Annotated[list[AnyMessage],add_messages] # used for storing messages in the state graph
    user_query: str
    # guardRails state
    guardrail_allowed : bool
    guardrail_reason : str
    # supervisor
    selected_agents:list[str]
    trip_constraints: dict[str,Any] # to understand the intent
    supervisor_reasoning:str

    flight_results: str
    hotel_results: str
    itinerary: str
    final_plan: str
    llm_call: int
# new budget + HITL state
    budget_results:str
    approval_request:str
    approved : bool
    human_feedback: str
    final_response:str


# shared helpers

KNOWN_AGENTS = {
    "flight_agent",
    "hotel_agent",
    "budget_agent",
    "itinerary_agent"
}
AGENT_ORDER = ["flight_agent", "hotel_agent", "budget_agent","itinerary_agent"]


def _invoke_json(messages: list[AnyMessage], context: str) -> dict[str, Any]:
    response = llm.invoke(messages)
    if not isinstance(response.content, str):
        raise ValueError(f"{context} response must be JSON text.")
    try:
        result = json.loads(response.content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{context} returned invalid JSON.") from exc
    if not isinstance(result, dict):
        raise ValueError(f"{context} response must be a JSON object.")
    return result


def _empty_constraints() -> dict[str, Any]:
    return{
        "destination":"",
        "origin":"",
        "duration":"",
        "budget":"",
        "travel_style":"",
        "special_preference":[],
    }

# supervisor agent and guard_rails

def supervisor_guardRail_agent(state: TravelState)-> TravelState:
    query = state["user_query"]
    guardrail_result = _invoke_json(
        [
            SystemMessage(content="""Classify whether the user request is travel-related.
    Allow travel planning and travel information such as flights, hotels, budgets, visas,
    transportation, sightseeing, food, packing, and itineraries. Block unrelated requests
    and requests for harmful or illegal instructions. Do not block valid travel requests
    just because details are missing.
    Return only a JSON object with boolean "allowed" and string "reason" fields."""),
            HumanMessage(content=query),
        ],
        "Guardrail",
    )
    allowed = guardrail_result.get("allowed")
    guardrail_reason = guardrail_result.get("reason")
    if not isinstance(allowed, bool) or not isinstance(guardrail_reason, str):
        raise ValueError("Guardrail response must contain boolean 'allowed' and string 'reason' fields.")

    if not allowed:
        reason = guardrail_reason.strip() or "I can only help with travel-related requests."
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "messages": [AIMessage(content=reason)],
        }

    supervisor_result = _invoke_json(
        [
            SystemMessage(content="""You are the supervisor of a travel-planning system.
    Select only the implemented specialist agents needed for the request:
    - flight_agent: flights, airports, airlines, routes, or airfare
    - hotel_agent: hotels, accommodation, neighborhoods, or places to stay
    itinerary_agent is always included by the application.
    Return only a JSON object matching this shape:
    {"selected_agents":["flight_agent","hotel_agent"],
     "trip_constraints":{"destination":"","origin":"","duration":"","budget":"",
     "travel_style":"","special_preference":[]},
     "reasoning":""}"""),
            HumanMessage(content=query),
        ],
        "Supervisor",
    )
    requested_agents = supervisor_result.get("selected_agents")
    constraints = supervisor_result.get("trip_constraints")
    reasoning = supervisor_result.get("reasoning")
    if (
        not isinstance(requested_agents, list)
        or any(not isinstance(name, str) for name in requested_agents)
        or not isinstance(constraints, dict)
        or not isinstance(reasoning, str)
    ):
        raise ValueError("Supervisor response has invalid or missing fields.")

    selected_agents = [
        name for name in AGENT_ORDER
        if name in requested_agents and name in KNOWN_AGENTS
    ]
    if "itinerary_agent" not in selected_agents:
        selected_agents.append("itinerary_agent")

    trip_constraints = _empty_constraints()
    trip_constraints.update({
        key: value for key, value in constraints.items()
        if key in trip_constraints
    })
    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason.strip(),
        "selected_agents": selected_agents,
        "trip_constraints": trip_constraints,
        "supervisor_reasoning": reasoning.strip(),
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
    }


# flight agent

def flight_agent(state: dict[str, Any]) -> dict[str, Any]:
    """
    Flight agent that searches for flights based on the user's query.

    Args:
        state: The selected agent's input.
    """
    # Extract the user's query from the state
    user_query = state.get("user_query", "")
    
    # Search for flights using the flight_tool
    flight_results = search_flights(user_query)
    
    
    return {
        "flight_results": flight_results,
        "messages": [AIMessage(content=f"Flight search results fetched:\n{flight_results}")],
        # "llm_call": state.get("llm_call", 0) + 1
    }

def hotel_agent(state: dict[str, Any]) -> dict[str, Any]:
    """
    Hotel agent that searches for hotels based on the user's query.

    Args:
        state: The selected agent's input.
    """
    # Extract the user's query from the state
    user_query = state.get("user_query", "")
    
    # Search for hotels using the tavily_tool
    hotel_results = tavily_search(user_query)
    
    return {
        "hotel_results": hotel_results,
        "messages": [AIMessage(content=f"Hotel search results fetched:\n{hotel_results}")],
        # "llm_call": state.get("llm_call", 0) + 1
    }

def budget_agent(state: dict[str, Any]) -> dict[str, Any]:

    prompt = f"""
    This is a realistic budget agent based on flight and hotel results.
    user_query:{state.get("user_query","")}
    Trip_constraints:{state.get("trip_constraints","")}
    "hotel_results": {state.get("hotel_results","")}
    "flight_results":{state.get("flight_results","")}

    return:
    1. estimatred cost catagory
    2. budget risk areas
    3. money saving suggestions
    4. overall feasibility


    """

    response = llm.invoke([
        SystemMessage(content="you are a tavel budget planner assistant"),
        HumanMessage(content=prompt)
    ])
    return{
        "budget_results": response.content,
        "messages": [AIMessage(content=f"Budget results fetched:\n{response.content}")],
    }

def selected_agent_worker(state: dict[str, Any]) -> dict[str, Any]:
    agent_name = state["agent_name"]
    if agent_name == "flight_agent":
        return flight_agent(state)
    if agent_name == "hotel_agent":
        return hotel_agent(state)
    raise ValueError(f"Unsupported selected agent: {agent_name}")


def route_after_supervisor(state: TravelState) -> str | list[Send]:
    if not state.get("guardrail_allowed", False):
        return END

    selected = [
        name for name in state.get("selected_agents", [])
        if name in {"flight_agent", "hotel_agent"}
    ]
    if not selected:
        return "itinerary_agent"

    return [
        Send("selected_agent_worker", {
            "agent_name": name,
            "user_query": state["user_query"],
        })
        for name in selected
    ]


def itinerary_agent(state: TravelState) -> TravelState:
    """
    Itinerary agent that generates an itinerary based on the user's query.

    Args:
        state (TravelState): The current state of the travel planning process.
    """
    # Extract the user's query from the state
    user_query = state.get("user_query", "")
    
    prompt = f"""Generate a travel itinerary based on the following 
    user query: {user_query}
    flight results: {state.get("flight_results", "")}
    hotel results: {state.get("hotel_results", "")}
    make the itinerary practical and budget-aware
    """
    response = llm.invoke([SystemMessage(content="You are a travel planning assistant."), HumanMessage(content=prompt)])

    approval_request = (
        "Please review the generated draft ininerary. Approve it to create the"
        " final polish plan, or provide feedback."
    )

    return {
        "itinerary": response.content,
        "approval_request": approval_request,
        "messages": [AIMessage(content=f"Itinerary generated:\n{response.content}")],
        "llm_call": state.get("llm_call", 0) + 1
    }

# HITL agent for initnerary approval

def human_approval_agent(state: TravelState)-> TravelState:
    review = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary",""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents",[]),
            "supervisor_reasoning": state.get("supervisor_reasoning",""),
            "expected_response":{
                "approved": True,
                "feedback":""
            },
        }
    )
    if not isinstance(review, dict):
        raise ValueError("Approval response must be an object.")
    approved = review.get("approved")
    human_feedback = review.get("feedback", "")
    if not isinstance(approved, bool) or not isinstance(human_feedback, str):
        raise ValueError("Approval response must contain a boolean 'approved' and string 'feedback'.")

    return{
        "approved": approved,
        "human_feedback": human_feedback.strip(),
    }


def final_agent(state: TravelState) -> TravelState:
    """
    Final agent that compiles the final travel plan based on the user's query.
    Args:
        state (TravelState): The current state of the travel planning process.
    """
    if state.get("approved", False):
        review_instructions = "The user approved the draft itinerary. Prepare the final plan."
    else:
        feedback = state.get("human_feedback", "").strip()
        review_instructions = (
            f"The user requested changes. Apply this feedback: {feedback}"
            if feedback
            else "The user requested changes. Improve the draft itinerary."
        )

    prompt = f"""Compile a final travel plan based on the following 
    Review instructions: {review_instructions}
    user query: {state.get("user_query", "")}
    Supervisor Constraints: {state.get("trip_constraints", "")}
    flight results: {state.get("flight_results", "")}
    hotel results: {state.get("hotel_results", "")}
    budget results: {state.get("budget_results", "")}
    draft itinerary: {state.get("itinerary", "")}
    format the final plan in a clear and concise manner, highlighting key details and recommendations.
    1. trip summary
    2. flight details
    3. hotel details
    4. day-by-day itinerary
    5. recommendations
    6. budget breakdown
    Important: Ensure that the final plan is well-structured and easy to read, with appropriate headings and bullet points where necessary.
    """
    response = llm.invoke([SystemMessage(content="You are a travel planning assistant."), HumanMessage(content=prompt)])
    return {
        "messages": [response],
        "final_response": str(response.content),
        "llm_call": state.get("llm_call", 0) + 1
    }

# build the state graph

graph = StateGraph(TravelState)
graph.add_node("supervisor", supervisor_guardRail_agent)
graph.add_node("selected_agent_worker", selected_agent_worker)
graph.add_node("budget_agent", budget_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("human_approval_agent", human_approval_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_after_supervisor)
graph.add_edge("selected_agent_worker", "budget_agent")
graph.add_edge("budget_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "human_approval_agent")
graph.add_edge("human_approval_agent", "final_agent")
graph.add_edge("final_agent", END)

# postgres saver for state graph
database_url = get_postgres_connection()
_conn = psycopg.connect(database_url,autocommit=True, row_factory=dict_row)

checkpoint = PostgresSaver(_conn)
checkpoint.setup()

travel_graph = graph.compile(checkpointer=checkpoint)



# function for fastapi 

def _format_travel_result(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    interrupts = result.get("__interrupt__", ())
    if interrupts:
        approval_request = interrupts[0].value
        return {
            "thread_id": thread_id,
            "status": "awaiting_approval",
            "answer": approval_request["question"],
            "approval_request": approval_request,
            "flight_results": result.get("flight_results", ""),
            "hotel_results": result.get("hotel_results", ""),
            "budget_results": result.get("budget_results", ""),
            "itinerary": result.get("itinerary", ""),
            "llm_call_count": result.get("llm_call", 0),
        }

    messages = result.get("messages", [])
    answer = result.get("final_response")
    if not isinstance(answer, str) or not answer:
        if not messages:
            raise RuntimeError("Travel graph completed without a response.")
        answer = str(messages[-1].content)
    return {
        "thread_id": thread_id,
        "status": "completed",
        "answer": answer,
        "approval_request": None,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "budget_results": result.get("budget_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_call_count": result.get("llm_call", 0),
    }


def run_travel_agent(user_input: str, tread_id: str | None = None) -> dict[str, Any]:
    """
    Run the travel agent with the given user input.

    Args:
        user_input (str): The user's query for travel planning.
        tread_id (str | None): Optional thread ID for tracking the state graph.

    Returns:
        dict: The final travel plan and related information.
    """
    if tread_id is None:
        tread_id = f"user_{uuid.uuid4().hex}"
    config={
        "configurable":{
            "thread_id":tread_id
        }
    }
    result = travel_graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ],
            "user_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "final_plan": "",
            "llm_call": 0
        },
        config=config
    )
    return _format_travel_result(result, tread_id)


def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    result = travel_graph.invoke(
        Command(resume={"approved": approved, "feedback": feedback}),
        config=config,
    )
    return _format_travel_result(result, thread_id)