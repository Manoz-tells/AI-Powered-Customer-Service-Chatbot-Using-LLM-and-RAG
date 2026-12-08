from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional


class SLAManager:

    def __init__(
        self,
        sla_minutes: int = 60,
        warning_percentage: float = 0.75,
        business_start_hour: int = 9,
        business_end_hour: int = 18,
        weekends: List[int] = None,
        holidays: List[str] = None,
        priority_sla_minutes: Optional[Dict[str, int]] = None
    ):
        self.sla_minutes = sla_minutes
        self.warning_percentage = warning_percentage
        self.business_start_hour = business_start_hour
        self.business_end_hour = business_end_hour

        # Monday = 0, Sunday = 6
        self.weekends = (
            list(weekends)
            if weekends is not None
            else [5, 6]
        )

        self.holidays = set(
            holidays
            if holidays is not None
            else []
        )

        self.priority_sla_minutes = (
            dict(priority_sla_minutes)
            if priority_sla_minutes is not None
            else {}
        )

    def update_config(
        self,
        sla_minutes: Optional[int] = None,
        warning_percentage: Optional[float] = None,
        business_start_hour: Optional[int] = None,
        business_end_hour: Optional[int] = None,
        weekends: Optional[List[int]] = None,
        holidays: Optional[List[str]] = None,
        priority_sla_minutes: Optional[Dict[str, int]] = None
    ) -> Dict[str, Any]:
        """Update SLA configuration dynamically at runtime."""
        if sla_minutes is not None:
            self.sla_minutes = sla_minutes
        if warning_percentage is not None:
            self.warning_percentage = warning_percentage
        if business_start_hour is not None:
            self.business_start_hour = business_start_hour
        if business_end_hour is not None:
            self.business_end_hour = business_end_hour
        if weekends is not None:
            self.weekends = list(weekends)
        if holidays is not None:
            self.holidays = set(holidays)
        if priority_sla_minutes is not None:
            self.priority_sla_minutes = dict(priority_sla_minutes)

        return {
            "sla_minutes": self.sla_minutes,
            "warning_percentage": self.warning_percentage,
            "business_start_hour": self.business_start_hour,
            "business_end_hour": self.business_end_hour,
            "weekends": self.weekends,
            "holidays": sorted(self.holidays),
            "priority_sla_minutes": self.priority_sla_minutes,
        }

    def add_holiday(self, holiday_date: str) -> None:
        self.holidays.add(holiday_date)

    def _is_working_day(self, current_time: datetime) -> bool:

        if current_time.weekday() in self.weekends:
            return False

        if current_time.strftime("%Y-%m-%d") in self.holidays:
            return False

        return True

    def _is_within_business_hours(
        self,
        current_time: datetime
    ) -> bool:

        return (
            self.business_start_hour
            <= current_time.hour
            < self.business_end_hour
        )

    def _calculate_working_minutes(
        self,
        start_time: datetime,
        current_time: datetime
    ) -> int:

        if current_time <= start_time:
            return 0

        total_minutes = 0
        cursor = start_time

        while cursor + timedelta(minutes=1) <= current_time:

            if (
                self._is_working_day(cursor)
                and self._is_within_business_hours(cursor)
            ):
                total_minutes += 1

            cursor += timedelta(minutes=1)

        return total_minutes

    def check_sla(
        self,
        start_time: datetime,
        current_time: datetime,
        priority: Optional[str] = None
    ) -> Dict[str, Any]:

        target_minutes = self.sla_minutes
        if priority and self.priority_sla_minutes:
            target_minutes = self.priority_sla_minutes.get(
                priority.lower(),
                self.sla_minutes
            )

        elapsed_minutes = self._calculate_working_minutes(
            start_time,
            current_time
        )

        warning_threshold = (
            target_minutes * self.warning_percentage
        )

        warning = (
            elapsed_minutes >= warning_threshold
            and elapsed_minutes < target_minutes
        )

        breached = elapsed_minutes >= target_minutes

        if breached:
            status = "breached"
        elif warning:
            status = "warning"
        else:
            status = "within_sla"

        return {
            "sla_minutes": target_minutes,
            "elapsed_working_minutes": elapsed_minutes,
            "warning_threshold_minutes": warning_threshold,
            "warning": warning,
            "breached": breached,
            "status": status,
            "auto_escalated": breached,
        }


if __name__ == "__main__":

    manager = SLAManager(
        sla_minutes=60,
        business_start_hour=9,
        business_end_hour=18
    )

    start = datetime(2026, 9, 11, 10, 0)
    current = datetime(2026, 9, 14, 10, 0)

    result = manager.check_sla(
        start_time=start,
        current_time=current
    )

    print(result)
