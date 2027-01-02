# SPDX-License-Identifier: Apache-2.0
"""Tests for the request limit that several schedulers share."""

import itertools
from unittest.mock import MagicMock

import pytest

from omlx.request import Request, SamplingParams
from omlx.request_pool import RequestPool
from omlx.scheduler import Scheduler, SchedulerConfig


@pytest.fixture
def make_scheduler(mock_model, mock_tokenizer):
    uids = itertools.count(1)

    def make(pool, max_num_seqs=8):
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(max_num_seqs=max_num_seqs, request_pool=pool),
        )
        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.insert.side_effect = lambda *a, **k: [next(uids)]
        scheduler.batch_generator.next_generated.return_value = []
        scheduler._ensure_batch_generator = MagicMock()
        return scheduler

    return make


def _add(scheduler, request_id, arrival_time):
    request = Request(
        request_id=request_id,
        prompt=[1, 2],
        sampling_params=SamplingParams(),
        arrival_time=arrival_time,
    )
    scheduler.add_request(request)


def _finish(scheduler, request_id):
    scheduler.running.pop(request_id)
    scheduler.requests.pop(request_id)


def test_requests_wait_for_a_slot_in_arrival_order_across_models(make_scheduler):
    pool = RequestPool(limit=1)
    first, second, third = (make_scheduler(pool) for _ in range(3))
    _add(first, "a", 1.0)
    _add(second, "b", 2.0)
    _add(third, "c", 3.0)
    for scheduler in (first, third, second):
        scheduler.step()
    assert (list(first.running), list(second.running), list(third.running)) == (
        ["a"],
        [],
        [],
    )

    _finish(first, "a")
    third.step()
    assert not third.running
    second.step()
    assert list(second.running) == ["b"]


def test_a_model_at_its_own_limit_does_not_hold_up_the_others(make_scheduler):
    pool = RequestPool(limit=2)
    limited, other = make_scheduler(pool, max_num_seqs=1), make_scheduler(pool)
    _add(limited, "a1", 1.0)
    _add(limited, "a2", 2.0)
    _add(other, "b", 3.0)

    limited.step()
    other.step()

    assert list(limited.running) == ["a1"]
    assert list(other.running) == ["b"]


def test_an_aborted_wait_gives_up_its_place(make_scheduler):
    pool = RequestPool(limit=1)
    running, waiting, later = (make_scheduler(pool) for _ in range(3))
    _add(running, "a", 1.0)
    running.step()
    _add(waiting, "b", 2.0)
    waiting.step()
    waiting.fail_all_requests()
    _finish(running, "a")
    _add(later, "c", 3.0)

    later.step()

    assert list(later.running) == ["c"]


def test_a_scheduler_outside_the_pool_is_neither_counted_nor_held(make_scheduler):
    pool = RequestPool(limit=1)
    exempt, member = make_scheduler(None), make_scheduler(pool)
    _add(member, "a", 1.0)
    member.step()
    _add(exempt, "b", 2.0)
    exempt.step()
    assert list(exempt.running) == ["b"]

    exempt.set_request_pool(pool)
    _finish(member, "a")
    _add(member, "c", 3.0)
    member.step()
    assert not member.running

    exempt.set_request_pool(None)
    member.step()
    assert list(member.running) == ["c"]
