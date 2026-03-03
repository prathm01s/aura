import json
import os

class StateManager:
    def __init__(self, filename="strategy_state.json"):
        self.filename = filename

    def save(self, state_dict):
        with open(self.filename, 'w') as f:
            json.dump(state_dict, f, indent=4)
        print(f"State saved to {self.filename}")

    def load(self):
        if not os.path.exists(self.filename):
            return {}
        try:
            with open(self.filename, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading state: {e}")
            return {}
