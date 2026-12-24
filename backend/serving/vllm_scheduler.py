"""vllm serve ... --scheduler-cls serving.vllm_scheduler.OvertakeScheduler

With PYTHONPATH=backend. Written for vLLM 0.19.1: the scheduler is not a public
interface. Use the async class unless the configuration turns async scheduling off,
as n-gram speculation does.
"""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from serving.overtake import Overtaking


class OvertakeScheduler(Overtaking, Scheduler):
    pass


class OvertakeAsyncScheduler(Overtaking, AsyncScheduler):
    pass
