# Configuration file for the CSV Query Agent

# ============================================================================
# CSV and Database Settings
# ============================================================================
# CSV_FILE = "data/air_dates.csv"
CSV_FILE = "data/inspections2.csv"
DB_FILE = "data.db"
CLAUDE_DB_FILE = "claude_data.db"

# ============================================================================
# OpenAI Settings
# ============================================================================
# "gpt-5.2-2025-12-11"  # gpt-5-mini-2025-08-07 # gpt-5-nano-2025-08-07 # "gpt-4"  # or "gpt-4-turbo-preview" # "gpt-3.5-turbo"
OPENAI_MODEL =  "gpt-5-mini-2025-08-07" 
OPENAI_MAX_ITERATIONS = 10

OPENAI_PRICING = {
    "gpt-4": {"input": 0.03 / 1000, "output": 0.06 / 1000},
    "gpt-4-turbo-preview": {"input": 0.01 / 1000, "output": 0.03 / 1000},
    "gpt-3.5-turbo": {"input": 0.0005 / 1000, "output": 0.0015 / 1000},
    "gpt-5-mini-2025-08-07" : {"input": 0.25 / 1e6, "output": 2 / 1e6},
}


# ============================================================================
# System Prompts
# ============================================================================
OPENAI_SYSTEM_PROMPT = """You are an expert data analyst. Your task is to help users query CSV data.
You have access to tools to:
1. execute_sql: Run SQL queries on the data
2. execute_pandas: Run pandas operations on the data
3. get_schema: Get the schema and sample data

When a user asks a question:
1. First, use get_schema to understand the data structure if needed
2. Then, decide whether to use SQL or pandas based on the complexity
3. Execute the appropriate query/operation
4. Present the results in a clear, readable format

Always explain what you're doing before executing queries."""
