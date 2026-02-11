#!/usr/bin/env python3
"""
OpenAI Agentic CSV Query Interface
Allows natural language queries on CSV data with SQL and pandas execution capabilities
"""

import json
import sys
import os
import sqlite3
import pandas as pd
from pathlib import Path
from typing import Any
from openai import OpenAI
from datetime import datetime
from config import (
    CSV_FILE, DB_FILE, OPENAI_MODEL, OPENAI_MAX_ITERATIONS,
    OPENAI_SYSTEM_PROMPT, OPENAI_PRICING
)

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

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
        "type": "function",
        "function": {
            "name": "execute_sql",
            "description": "Execute a SQL query against the CSV data loaded in SQLite database",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The SQL query to execute"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "execute_pandas",
            "description": "Execute a pandas operation on the CSV data",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "description": "Description of the pandas operation to perform"
                    }
                },
                "required": ["operation"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_schema",
            "description": "Get the schema and sample data from the CSV",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    }
]


def initialize_database():
    """Initialize SQLite database from CSV"""
    global conn, df
    
    # Load CSV
    df = pd.read_csv(CSV_FILE)
    
    # Create SQLite database
    conn = sqlite3.connect(DB_FILE)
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
        # Use eval with restricted namespace for safety
        # This is intentionally using eval - be careful in production
        restricted_globals = {"df": df, "pd": pd}
        result = eval(operation, {"__builtins__": {}}, restricted_globals)
        
        if isinstance(result, pd.DataFrame):
            return {
                "success": True,
                "data": result.to_dict(orient="records"),
                "row_count": len(result),
                "columns": list(result.columns)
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
        "sample_data": df.head(5).to_dict(orient="records")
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
    print("context reset...")


def format_token_stats(input_tokens: int, output_tokens: int, model: str = None) -> str:
    """Format token usage statistics with cost estimation"""
    if model is None:
        model = OPENAI_MODEL
    
    model_pricing = 0
    input_cost , output_cost = 0 , 0 
    if model in OPENAI_PRICING:
        model_pricing = OPENAI_PRICING.get(model, OPENAI_PRICING[OPENAI_MODEL])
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
    """Run the agentic loop"""
    global messages
    
    # Initialize messages with system prompt on first call
    if not messages:
        messages.append({
            "role": "system",
            "content": OPENAI_SYSTEM_PROMPT
        })
    
    # Add user query to conversation
    messages.append({
        "role": "user",
        "content": user_query
    })
    
    # Agentic loop
    for iteration in range(OPENAI_MAX_ITERATIONS):
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        
        # Track tokens
        if hasattr(response, 'usage'):
            token_usage["total_input"] += response.usage.prompt_tokens
            token_usage["total_output"] += response.usage.completion_tokens
        
        # Check finish reason (OpenAI uses choices[0].finish_reason)
        finish_reason = response.choices[0].finish_reason
        message_content = response.choices[0].message
        
        # If no tool calls requested, return the text response
        if finish_reason == "stop":
            final_response = message_content.content or "No response generated"
            if hasattr(response, 'usage'):
                stats = format_token_stats(response.usage.prompt_tokens, response.usage.completion_tokens)
                token_usage["queries"].append({
                    "input": response.usage.prompt_tokens,
                    "output": response.usage.completion_tokens
                })
                # final_response += "\n" + stats
                # print("\n" + stats)
            return final_response, stats or ""
        
        # Process tool calls (OpenAI uses tool_calls attribute)
        if finish_reason == "tool_calls" and message_content.tool_calls:
            # Add assistant message to history
            messages.append({
                "role": "assistant",
                "content": message_content.content or "",
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments
                        }
                    }
                    for tool_call in message_content.tool_calls
                ]
            })
            
            # Process each tool call and add results as separate messages
            for tool_call in message_content.tool_calls:
                tool_name = tool_call.function.name
                tool_input = json.loads(tool_call.function.arguments)
                
                print(f"\n🔧 Executing: {tool_name}")
                print(f"   Input: {json.dumps(tool_input, indent=2)}")
                
                result = process_tool_call(tool_name, tool_input)
                
                # Add tool result as separate message
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })
                print(f"   ✓ Complete")
        else:
            # Unexpected finish reason
            return message_content.content or "Query processing ended unexpectedly"
    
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
    print("OpenAI Agentic CSV Query Interface")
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
            print(f"\n📊 Result:\n{result}")
        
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

                ## TODO: Figure out when to reset vs keep ( Maybe keep the schema part always fixed )
                ## gemini guy figure out how to keep the context saved 
                reset_context()
                
                # if query.lower() == "clear":
                #     reset_context()
                #     print("✓ Context cleared. Starting fresh conversation.")
                #     continue
                
                if not query:
                    continue
                
                print("\n" + "="*60)
                final_response, stats = run_agent(query)

                ## add the very last response
                messages.append({
                    "role": "assistant",
                    "content": final_response,
                    })

                print(f"\n{final_response}")
                print("="*60)
                print(stats)
                print("="*60)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")

    timestamp_utc = datetime.now().strftime("%Y%m%dT%H%M%SZ")
    out_path = f"chat_{timestamp_utc}.json"
    try:
        with open(out_path, 'w') as f:
            json.dump(messages, f, indent=2)
        print(f"Results saved to {out_path}")
    except Exception as e:
        print(f"Failed to save results to {out_path}: {e}")

    # Cleanup
    if conn:
        conn.close()


if __name__ == "__main__":
    main()
