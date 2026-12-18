"""Launch the Smart Waste Edge AI Console (always-on camera auto-detected for Windows or Pi 3B)."""

import os
import uvicorn

if __name__ == "__main__":
    os.environ.setdefault("WASTE_AI_AUTO_CAMERA", "1")
    uvicorn.run("waste_ai.api.app:app", host="127.0.0.1", port=8000, reload=False)
