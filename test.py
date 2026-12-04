"""import json

from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights
from backend import run_travel_agent"""
import asyncio
# from tools.mcp_client_test import get_all_tools,tavily_mcp_search
from tools.mcp_client import get_all_tools
"""tavily search is a function that takes a query and an optional limit parameter, 
and returns the search results from the Tavily API. 
The results are formatted as a string with each result on a new line, 
including the title, URL, and a snippet of content. 
The snippet is truncated to 300 characters if it exceeds that length.
limit is set to 3 in this case, so it will return a maximum of 3 results for the query""" 

# results = tavily_search("best restaurants", limit=3)
# results = search_flights("Flights from JFK to LHR", limit=10)
# print(json.dumps(results, indent=2, ensure_ascii=False)) 
"""user_input = input("Enter your travel query: ")
results = run_travel_agent(
    user_input,
    "test_user"
)
print(f"\nFinal Answer:\n{results['answer']}\n")"""

if __name__ == "__main__":
    query = "latest news about ai"
    result = asyncio.run(get_all_tools())
    print(result)
