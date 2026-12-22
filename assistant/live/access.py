"""Выбор владельца ПК для Live. У телефона и ПК один срок действия разрешения."""

from __future__ import annotations

from time import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AccessMode = Literal["ask", "month", "full"]
MONTH_SECONDS = 30 * 24 * 60 * 60


class LiveAccess(BaseModel):
    """Срок фиксируется на ПК только при выборе режима. Перезапуск его не продлевает."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: AccessMode = "ask"
    expires_at: int = Field(0, ge=0, strict=True)  # секунды Unix, только для month

    @property
    def effective(self) -> AccessMode:
        # Проверяем перед каждым действием. Без срока или при откате часов
        # за начало разрешённого интервала возвращаемся к подтверждениям.
        if self.mode == "month" and not 0 < self.expires_at - time() <= MONTH_SECONDS:
            return "ask"
        return self.mode

    def select(self, mode: AccessMode) -> LiveAccess:
        if mode == "month":
            if self.effective == "month":
                return self
            return LiveAccess(mode=mode, expires_at=int(time()) + MONTH_SECONDS)
        return LiveAccess(mode=mode)
