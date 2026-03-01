import json
import os
from datetime import datetime
from typing import Optional
from logger import get_logger
BASE_DIR = os.environ.get("BASE_DIR", "")

logger = get_logger("book_agent.key_manager")

class APIKeyManager:
    """Lightweight API Key manager for multiple services (Ollama, Gemini, Groq) with hourly rate-limit tracking."""
    
    # Store service-specific rate limits (requests per hour)
    def __init__(self, keys_file=os.path.join(BASE_DIR, "api_keys.json") if BASE_DIR else "api_keys.json", max_uses_config=None):
        self.keys_file = keys_file
        self.max_uses_config = max_uses_config or {
            "ollama": 108,      # ~120/hour with buffer
            "gemini": 20,       # Custom: 20 per DAY
            "groq": 1800        # Free tier limit: 30 RPM -> 1,800/hour
        }
        self._keys_data = self._load_keys()
        
    def _load_keys(self) -> dict:
        if not os.path.exists(self.keys_file):
            return {}
        try:
            with open(self.keys_file, "r") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_keys(self):
        with open(self.keys_file, "w") as f:
            json.dump(self._keys_data, f, indent=2)

    def get_valid_key(self, service: str) -> Optional[str]:
        """Returns the first available valid key for a service and increments its usage."""
        
        # Decide if this service tracks by HOUR or by DAY
        # Gemini is requested to track per Day. Ollama and Groq track per Hour.
        if service == "gemini":
            current_time_str = datetime.now().strftime("%Y-%m-%d") # Just the day
            reset_label = "today"
        else:
            current_time_str = datetime.now().strftime("%Y-%m-%d %H:00") # The current hour
            reset_label = "this hour"
            
        service_keys = self._keys_data.get(service, {})
        if not service_keys:
            logger.warning(f"No keys configured for service: {service}")
        
        for key, data in service_keys.items():
            # Reset usage list if it's a new tracking period
            last_used_date = data.get("last_used_date", "")
            if last_used_date != current_time_str:
                data["daily_uses"] = 0
                data["last_used_date"] = current_time_str
            
            # Check rate limits and active status
            max_limit = self.max_uses_config.get(service, 100) # Fallback limit if requested service not in config
            if data.get("active", True) and data.get("daily_uses", 0) < max_limit:
                data["daily_uses"] += 1
                self._save_keys()
                return key
                
        logger.error(f"No valid/active keys available for {service} that have not hit the {reset_label} limit.")
        return None

    def mark_key_failed(self, service: str, key: str):
        """Marks a key as inactive if it consistently fails."""
        if service in self._keys_data and key in self._keys_data[service]:
            logger.warning(f"Marking key for {service} as failed/inactive.")
            self._keys_data[service][key]["active"] = False
            self._save_keys()

# Initialize a global singleton instance for lightweight access
key_manager = APIKeyManager()
