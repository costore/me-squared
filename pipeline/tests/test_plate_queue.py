from pathlib import Path
import threading
import pytest
from scripts import plate_queue as q


def test_dont_launch_second_job_on_cpu_or_low_memory():
    gb=1024**3
    assert q.slots('HIP',80*gb,8)==2
    assert q.slots('HIP',80*gb,1)==1
    assert q.slots('CPU',80*gb,8)==1
    assert q.slots('HIP',15*gb,9)==1


def test_queue_waits_for_each_worker_and_orders_by_input():
    e=threading.Event()
    done=[]
    def process(n):
        if n==0:
            assert e.wait(5)
        if n==1:
            e.set()
        done.append(n)
        return n*n
    assert q.queue([0,1,2],2,process)==[0,1,4]
    assert sorted(done)==[0,1,2]


def test_pending_work_is_not_silently_ignored_and_duplicates_fail():
    def process(n):
        if n==0:
            raise ValueError('bad plate')
        return n
    with pytest.raises(ValueError,match='bad plate'):
        q.queue([0,1,2],2,process)
    with pytest.raises(ValueError,match='view'):
        q.plan([(Path('a.blend'),'front',{}),(Path('b.blend'),'front',{})])
    with pytest.raises(ValueError):
        q.plan([(Path('a.blend'),'../outside',{})])
    with pytest.raises(ValueError):
        q.queue([1],0,process)
