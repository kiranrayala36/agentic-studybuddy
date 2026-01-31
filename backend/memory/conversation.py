from typing import Dict, List, Optional
from datetime import datetime, timedelta
import json
import os
from threading import Lock

class ConversationMemory:
    def __init__(self, max_history: int = 50, cleanup_hours: int = 24):
        self.conversations: Dict[str, List[Dict]] = {}
        self.max_history = max_history
        self.cleanup_hours = cleanup_hours
        self._lock = Lock()
        self.memory_file = "conversation_memory.json"
        self._load_memory()
    
    def add_message(self, session_id: str, role: str, content: str, metadata: Optional[Dict] = None):
        with self._lock:
            if session_id not in self.conversations:
                self.conversations[session_id] = []
            
            message = {
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat(),
                "metadata": metadata or {}
            }
            
            self.conversations[session_id].append(message)
            
            # Keep only recent messages
            if len(self.conversations[session_id]) > self.max_history:
                self.conversations[session_id] = self.conversations[session_id][-self.max_history:]
            
            self._save_memory()
    
    def get_history(self, session_id: str, limit: Optional[int] = None) -> List[Dict]:
        with self._lock:
            history = self.conversations.get(session_id, [])
            if limit:
                return history[-limit:]
            return history
    
    def clear_session(self, session_id: str):
        with self._lock:
            if session_id in self.conversations:
                del self.conversations[session_id]
                self._save_memory()
    
    def cleanup_old_conversations(self):
        cutoff_time = datetime.now() - timedelta(hours=self.cleanup_hours)
        with self._lock:
            sessions_to_remove = []
            for session_id, messages in self.conversations.items():
                if messages and datetime.fromisoformat(messages[-1]["timestamp"]) < cutoff_time:
                    sessions_to_remove.append(session_id)
            
            for session_id in sessions_to_remove:
                del self.conversations[session_id]
            
            if sessions_to_remove:
                self._save_memory()
    
    def _save_memory(self):
        try:
            with open(self.memory_file, 'w') as f:
                json.dump(self.conversations, f, indent=2)
        except Exception:
            pass  # Fail silently in production
    
    def _load_memory(self):
        try:
            if os.path.exists(self.memory_file):
                with open(self.memory_file, 'r') as f:
                    self.conversations = json.load(f)
        except Exception:
            self.conversations = {}

# Global memory instance
memory = ConversationMemory()