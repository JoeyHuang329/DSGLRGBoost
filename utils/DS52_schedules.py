"""
DS52_schedules.py — λ / α schedule 類別家族
============================================
所有 schedule 都是可呼叫物件 (callable)，
透過 __call__(t: int) -> float 對應 GBDT 第 t 輪。

OOP 結構：
    BaseSchedule (ABC)
        ├── ConstantSchedule
        ├── LinearWarmupSchedule    （λ schedule 常用：暖機到峰值後保持）
        └── LinearGrowthSchedule    （EMA α 常用：線性遞增到 ceiling）
"""

from abc import ABC, abstractmethod


class BaseSchedule(ABC):
    """Callable schedule 抽象基類。子類需實作 __call__。"""

    @abstractmethod
    def __call__(self, t: int) -> float:
        """回傳第 t 輪的 schedule 值。"""
        ...

    def describe(self) -> str:
        """以字串描述 schedule 配置（用於日誌與論文表）。"""
        return self.__class__.__name__


class ConstantSchedule(BaseSchedule):
    """固定值 schedule，全程不變。"""

    def __init__(self, value: float) -> None:
        self.value = float(value)

    def __call__(self, t: int) -> float:
        return self.value

    def describe(self) -> str:
        return f"Constant({self.value:g})"


class LinearWarmupSchedule(BaseSchedule):
    """
    線性暖機到峰值後保持（λ 常用）。

        f(t) = max( min(peak * t / warmup_steps, peak), floor )

    參數
    ----
    peak          : 暖機完成後的目標值
    warmup_steps  : 從 floor 線性升到 peak 需要的步數
    floor         : 第 0 輪的下限（防止訓練開始時就 0）
    """

    def __init__(self, peak: float, warmup_steps: int, floor: float = 1e-6) -> None:
        if peak < floor:
            raise ValueError(f"peak ({peak}) 不能小於 floor ({floor})")
        if warmup_steps <= 0:
            raise ValueError(f"warmup_steps 必須 > 0，得到 {warmup_steps}")
        self.peak         = float(peak)
        self.warmup_steps = int(warmup_steps)
        self.floor        = float(floor)

    def __call__(self, t: int) -> float:
        return max(min(self.peak * t / self.warmup_steps, self.peak), self.floor)

    def describe(self) -> str:
        return (
            f"LinearWarmup(peak={self.peak:g}, "
            f"warmup={self.warmup_steps}, floor={self.floor:g})"
        )


class LinearGrowthSchedule(BaseSchedule):
    """
    線性遞增到天花板（EMA α 常用）。

        f(t) = min(start + growth_rate * t, ceiling)

    參數
    ----
    start         : t=0 的初始值
    growth_rate   : 每輪增量
    ceiling       : 最大值
    """

    def __init__(self, start: float, growth_rate: float, ceiling: float) -> None:
        if start > ceiling:
            raise ValueError(f"start ({start}) 不能大於 ceiling ({ceiling})")
        self.start       = float(start)
        self.growth_rate = float(growth_rate)
        self.ceiling     = float(ceiling)

    def __call__(self, t: int) -> float:
        return min(self.start + self.growth_rate * t, self.ceiling)

    def describe(self) -> str:
        return (
            f"LinearGrowth(start={self.start:g}, "
            f"rate={self.growth_rate:g}, ceiling={self.ceiling:g})"
        )
