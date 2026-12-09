import os

# Must run before any app module is imported:
# - load_dotenv() never overrides variables that are already set
# - langsmith caches env lookups after the first read
os.environ["LANGSMITH_TRACING"] = "false"