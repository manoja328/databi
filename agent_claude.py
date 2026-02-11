#!/usr/bin/env python3
"""
Claude Agentic CSV Query Interface (using Anthropic API)
Alternative implementation using Claude which has better tool use capabilities
"""

import json
import sys
import os
import sqlite3
import pandas as pd
from pathlib import Path
from typing import Any
from anthropic import Anthropic
from config import (
    CSV_FILE, CLAUDE_DB_FILE, CLAUDE_MODEL, CLAUDE_MAX_ITERATIONS,
    CLAUDE_MAX_TOKENS, CLAUDE_SYSTEM_PROMPT, CLAUDE_PRICING
)

# Initialize Anthropic client
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# Global state
df = None
conn = None
messages = []  # Persistent conversation history

# Token tracking
token_usage = {
    "total_input": 0,
    "total_output": 0,
    "queries": []
}

# Define tools for the agent
tools = [
    {
        "name": "execute_sql",
        "description": "Execute a SQL query against the CSV data loaded in SQLite database",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The SQL SELECT query to execute against the data table"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "execute_pandas",
        "description": "Execute a pandas operation on the CSV data for analysis",
        "input_schema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "description": "Python code using pandas (df) to perform the analysis. Example: 'df.groupby(\"column\").size()'"
                }
            },
            "required": ["operation"]
        }
    },
    {
        "name": "get_schema",
        "description": "Get the schema, data types, and sample data from the CSV",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    }
]


def initialize_database():
    """Initialize SQLite database from CSV"""
    global conn, df
    
    # Load CSV
    df = pd.read_csv(CSV_FILE)
    
    # Create SQLite database
    conn = sqlite3.connect(CLAUDE_DB_FILE)
    df.to_sql("data", conn, if_exists="replace", index=False)
    print(f"✓ Database initialized from {CSV_FILE}")
    print(f"  Rows: {len(df)}, Columns: {list(df.columns)}")


def execute_sql(query: str) -> dict[str, Any]:
    """Execute SQL query"""
    try:
        result = pd.read_sql_query(query, conn)
        return {
            "success": True,
            "data": result.to_dict(orient="records"),
            "row_count": len(result),
            "columns": list(result.columns)
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def execute_pandas(operation: str) -> dict[str, Any]:
    """Execute pandas operation based on description"""
    try:
        restricted_globals = {"df": df, "pd": pd}
        result = eval(operation, {"__builtins__": {}}, restricted_globals)
        
        if isinstance(result, pd.DataFrame):
            return {
                "success": True,
                "data": result.to_dict(orient="records"),
                "row_count": len(result),
                "columns": list(result.columns)
            }
        elif isinstance(result, pd.Series):
            return {
                "success": True,
                "data": result.to_dict()
            }
        else:
            return {
                "success": True,
                "result": str(result)
            }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def get_schema() -> dict[str, Any]:
    """Get schema and sample data"""
    return {
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "sample_data": df.head(5).to_dict(orient="records"),
        "null_counts": df.isnull().sum().to_dict()
    }


def process_tool_call(tool_name: str, tool_input: dict) -> str:
    """Process tool calls from the model"""
    if tool_name == "execute_sql":
        result = execute_sql(tool_input["query"])
    elif tool_name == "execute_pandas":
        result = execute_pandas(tool_input["operation"])
    elif tool_name == "get_schema":
        result = get_schema()
    else:
        result = {"error": f"Unknown tool: {tool_name}"}
    
    return json.dumps(result)


def reset_context() -> None:
    """Reset conversation history for new session"""
    global messages
    messages.clear()


def format_token_stats(input_tokens: int, output_tokens: int, model: str = None) -> str:
    """Format token usage statistics with cost estimation"""
    if model is None:
        model = CLAUDE_MODEL
    
    model_pricing = CLAUDE_PRICING.get(model, CLAUDE_PRICING[CLAUDE_MODEL])
    input_cost = input_tokens * model_pricing["input"]
    output_cost = output_tokens * model_pricing["output"]
    total_cost = input_cost + output_cost
    
    stats = f"""
📊 Token Usage:
   Input:  {input_tokens:,} tokens (${input_cost:.4f})
   Output: {output_tokens:,} tokens (${output_cost:.4f})
   Total:  {input_tokens + output_tokens:,} tokens (${total_cost:.4f})"""
    
    return stats


def run_agent(user_query: str) -> str:
    """Run the agentic loop with Claude"""
    global messages
    
    # Add user query to persistent conversation
    messages.append({
        "role": "user",
        "content": user_query
    })
    
    # Agentic loop
    for iteration in range(CLAUDE_MAX_ITERATIONS):
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=CLAUDE_MAX_TOKENS,
            system=CLAUDE_SYSTEM_PROMPT,
            tools=tools,
            messages=messages
        )
        
        # Track tokens
        if hasattr(response, 'usage'):
            query_tokens = {
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens
            }
            token_usage["total_input"] += response.usage.input_tokens
            token_usage["total_output"] += response.usage.output_tokens
        
        # Check stop reason
        if response.stop_reason == "end_turn":
            # Extract final text response
            for block in response.content:
                if hasattr(block, 'text'):
                    final_response = block.text
                    stats = format_token_stats(query_tokens["input"], query_tokens["output"])
                    token_usage["queries"].append(query_tokens.copy())
                    final_response += "\n" + stats
                    return final_response
            break
        
        # Process tool use
        if response.stop_reason == "tool_use":
            # Collect all tool results
            tool_results = []
            assistant_content = response.content
            
            # Add assistant response to messages
            messages.append({
                "role": "assistant",
                "content": assistant_content
            })
            
            # Process each tool call
            for block in response.content:
                if block.type == "tool_use":
                    tool_name = block.name
                    tool_input = block.input
                    tool_use_id = block.id
                    
                    print(f"\n🔧 Executing: {tool_name}")
                    print(f"   Input: {json.dumps(tool_input, indent=2)}")
                    
                    result = process_tool_call(tool_name, tool_input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": result
                    })
                    print(f"   ✓ Complete")
            
            # Add tool results to messages
            messages.append({
                "role": "user",
                "content": tool_results
            })
        else:
            # Unexpected stop reason, return text if available
            for block in response.content:
                if hasattr(block, 'text'):
                    return block.text
            break
    
    return "Query processing completed but no final response generated."


def load_queries_from_file(filepath: str) -> list[str]:
    """Load queries from a text file (one query per line)"""
    queries = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    queries.append(line)
        return queries
    except FileNotFoundError:
        print(f"Error: File {filepath} not found")
        return []


def main():
    """Main entry point"""
    print("=" * 60)
    print("Claude Agentic CSV Query Interface")
    print("=" * 60)
    
    # Initialize database
    initialize_database()
    print()
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        print(f"📂 Loading queries from: {filepath}\n")
        queries = load_queries_from_file(filepath)
        
        if not queries:
            print("No queries found in file.")
            return
        
        # Reset context for batch mode (each query is independent)
        reset_context()
        
        for i, query in enumerate(queries, 1):
            print(f"\n{'='*60}")
            print(f"Query {i}: {query}")
            print('='*60)
            result = run_agent(query)
            print(f"\n{result}")
        
        # Summary at end
        if token_usage["queries"]:
            print(f"\n{'='*60}")
            print("📈 Session Summary")
            print('='*60)
            total_input = sum(q["input"] for q in token_usage["queries"])
            total_output = sum(q["output"] for q in token_usage["queries"])
            print(f"Total queries: {len(token_usage['queries'])}")
            print(format_token_stats(total_input, total_output))
    else:
        # Interactive mode - read from stdin
        print("📝 Interactive Mode (Enter 'exit' to quit)")
        print("-" * 60)
        
        while True:
            try:
                query = input("\n🔍 Enter your query: ").strip()
                
                if query.lower() == "exit":
                    print("Goodbye!")
                    break
                
                if query.lower() == "clear":
                    reset_context()
                    print("✓ Context cleared. Starting fresh conversation.")
                    continue
                
                if not query:
                    continue
                
                print("\n" + "="*60)
                result = run_agent(query)
                print(f"\n{result}")
                print("="*60)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    # Cleanup
    if conn:
        conn.close()


if __name__ == "__main__":
    main()
