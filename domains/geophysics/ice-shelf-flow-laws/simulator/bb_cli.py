"""Internal verifier transport location; there is no agent-facing simulator API."""
import os
SERVER_URL = os.environ.get("BB_SERVER_URL", "http://127.0.0.1:8000")
