import os
from typing import Final

# Retrieve Hugging Face authentication token from the environment.
# It is recommended to set the token in the environment variable
# `HUGGING_FACE_TOKEN` to avoid hard‑coding secrets in source code.
HUGGING_FACE_TOKEN: Final[str] = os.getenv("HUGGING_FACE_TOKEN")

if not HUGGING_FACE_TOKEN:
    raise EnvironmentError(
        "Hugging Face token not found. Please set the 'HUGGING_FACE_TOKEN' environment variable."
    )
