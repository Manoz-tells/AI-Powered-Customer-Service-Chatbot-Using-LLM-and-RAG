from datetime import datetime
from typing import Dict, Any, List, Optional, Set


class TicketRouter:

    def __init__(
        self,
        business_start_hour: int = 9,
        business_end_hour: int = 18,
        weekends: Optional[List[int]] = None,
        holidays: Optional[List[str]] = None,
        max_workload: int = 10
    ):
        self.business_start_hour = business_start_hour
        self.business_end_hour = business_end_hour
        self.weekends = set(weekends) if weekends is not None else {5, 6}
        self.holidays: Set[str] = set(holidays) if holidays is not None else set()
        self.max_workload = max_workload

    def _is_within_business_hours(
        self,
        current_hour: int,
        current_time: Optional[datetime] = None
    ) -> bool:
        if current_time is not None:
            if current_time.weekday() in self.weekends:
                return False
            if current_time.strftime("%Y-%m-%d") in self.holidays:
                return False
            current_hour = current_time.hour

        return (
            self.business_start_hour
            <= current_hour
            < self.business_end_hour
        )

    def route_ticket(
        self,
        issue_type: str,
        agents: List[Dict[str, Any]],
        current_hour: int = 12,
        current_time: Optional[datetime] = None,
        priority: str = "medium"
    ) -> Dict[str, Any]:

        within_business_hours = self._is_within_business_hours(
            current_hour=current_hour,
            current_time=current_time
        )

        if not within_business_hours:
            if priority.lower() in {"critical", "urgent"}:
                return {
                    "assigned": False,
                    "agent": None,
                    "reason": "Outside business hours; routed to on-call queue",
                    "queue": "on-call"
                }
            return {
                "assigned": False,
                "agent": None,
                "reason": "Outside business hours",
                "queue": "after_hours"
            }

        suitable_agents = []
        fallback_agents = []

        for agent in agents:

            if not agent.get("available", False):
                continue

            if agent.get("workload", 0) >= self.max_workload:
                continue

            skills = [
                skill.lower()
                for skill in agent.get("skills", [])
            ]

            if issue_type.lower() in skills:
                suitable_agents.append(agent)
            elif "general" in skills or "escalation" in skills:
                fallback_agents.append(agent)

        if not suitable_agents and fallback_agents:
            selected_agent = min(
                fallback_agents,
                key=lambda agent: agent.get("workload", 0)
            )
            selected_agent["workload"] = selected_agent.get("workload", 0) + 1
            return {
                "assigned": True,
                "agent": selected_agent["name"],
                "reason": "Specialist team unavailable; routed to fallback escalation/general agent",
                "queue": "overflow-assigned"
            }

        if not suitable_agents:
            return {
                "assigned": False,
                "agent": None,
                "reason": "No available agent with required skill; placed in overflow escalation queue",
                "queue": "overflow-escalation"
            }

        selected_agent = min(
            suitable_agents,
            key=lambda agent: agent.get("workload", 0)
        )
        selected_agent["workload"] = selected_agent.get("workload", 0) + 1

        return {
            "assigned": True,
            "agent": selected_agent["name"],
            "reason": "Agent selected by skill, availability, and workload",
            "queue": "assigned"
        }


if __name__ == "__main__":

    router = TicketRouter()

    agents = [
        {
            "name": "Agent A",
            "skills": ["refund"],
            "available": True,
            "workload": 5
        },
        {
            "name": "Agent B",
            "skills": ["technical"],
            "available": True,
            "workload": 2
        },
        {
            "name": "Agent C",
            "skills": ["payment"],
            "available": False,
            "workload": 0
        }
    ]

    result = router.route_ticket(
        issue_type="payment",
        agents=agents,
        current_hour=14
    )

    print(result)
