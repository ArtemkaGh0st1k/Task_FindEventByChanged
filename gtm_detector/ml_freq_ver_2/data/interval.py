from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Interval:
    """Мероприятия: период эффетка"""

    start: date 
    end: date

    def covers(self, day: date, last_day: date) -> bool:
            return self.start <= day <= (self.end or last_day)
    
    