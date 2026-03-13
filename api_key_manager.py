"""
API Key Manager - Handles multiple API keys with rotation every 4 hours.
"""
import os
import time
from datetime import datetime, timedelta
from typing import List, Optional
from dotenv import load_dotenv

# Load .env file
load_dotenv()


class APIKeyManager:
    """Manages multiple API keys with rotation every 4 hours."""
    
    def __init__(self, rotation_hours: int = 4):
        """
        Initialize API key manager.
        
        Args:
            rotation_hours: Hours between key rotations (default: 4)
        """
        self.rotation_hours = rotation_hours
        self.keys: List[str] = []
        self.current_index = 0
        self.last_rotation = datetime.now()
        self._load_keys()
    
    def _load_keys(self):
        """Load API keys from .env file."""
        # Try to get keys from .env
        keys_str = os.getenv('OLLAMA_API_KEYS', '')
        
        if keys_str:
            # Split by comma and clean up
            self.keys = [k.strip() for k in keys_str.split(',') if k.strip()]
        
        # Fallback to single key if no multiple keys
        if not self.keys:
            single_key = os.getenv('OLLAMA_API_KEY', '')
            if single_key:
                self.keys = [single_key]
        
        if not self.keys:
            print("WARNING: No API keys found in .env file!")
        else:
            print(f"Loaded {len(self.keys)} API key(s)")
    
    def get_current_key(self) -> Optional[str]:
        """Get current active API key, rotating if needed."""
        self._check_rotation()
        
        if not self.keys:
            return None
        
        return self.keys[self.current_index]
    
    def _check_rotation(self):
        """Check if it's time to rotate to next key."""
        now = datetime.now()
        time_diff = now - self.last_rotation
        
        if time_diff >= timedelta(hours=self.rotation_hours):
            # Time to rotate
            if len(self.keys) > 1:
                self.current_index = (self.current_index + 1) % len(self.keys)
                self.last_rotation = now
                print(f"API key rotated to index {self.current_index} at {now.strftime('%H:%M:%S')}")
    
    def rotate_now(self):
        """Force rotate to next key immediately."""
        if len(self.keys) > 1:
            self.current_index = (self.current_index + 1) % len(self.keys)
            self.last_rotation = datetime.now()
            print(f"API key manually rotated to index {self.current_index}")
    
    def get_key_info(self) -> dict:
        """Get information about current key status."""
        now = datetime.now()
        next_rotation = self.last_rotation + timedelta(hours=self.rotation_hours)
        time_until_rotation = next_rotation - now
        
        return {
            'total_keys': len(self.keys),
            'current_index': self.current_index,
            'last_rotation': self.last_rotation.strftime('%Y-%m-%d %H:%M:%S'),
            'next_rotation': next_rotation.strftime('%Y-%m-%d %H:%M:%S'),
            'time_until_rotation_minutes': max(0, time_until_rotation.total_seconds() / 60)
        }


# Global instance
_key_manager = None

def get_key_manager() -> APIKeyManager:
    """Get or create global API key manager instance."""
    global _key_manager
    if _key_manager is None:
        _key_manager = APIKeyManager(rotation_hours=4)
    return _key_manager


def get_current_api_key() -> Optional[str]:
    """Convenience function to get current API key."""
    return get_key_manager().get_current_key()


if __name__ == "__main__":
    # Test the key manager
    manager = APIKeyManager()
    print("Key info:", manager.get_key_info())
    print("Current key:", manager.get_current_key()[:20] + "..." if manager.get_current_key() else "None")
