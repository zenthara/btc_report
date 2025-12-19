from typing import Dict, Any


class ModuleReport:
    def __init__(self, data: Dict[str, Any]):
        self.data = data

    def generate_user_report(self) -> str:
        raise NotImplementedError

    def generate_ai_report(self) -> Dict[str, Any]:
        raise NotImplementedError