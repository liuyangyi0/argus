"""Webhook admission and recovery with a fake clock and no network."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from argus.alerts.dispatcher import AlertDispatcher, _CircuitBreakerOpenError
from argus.alerts.grader import Alert
from argus.config.schema import AlertConfig, AlertSeverity, WebhookConfig
from argus.core import circuit_breaker
from argus.core.circuit_breaker import CircuitState

_run_worker = AlertDispatcher._webhook_worker


@pytest.fixture
def webhook(tmp_path, monkeypatch):
    now = Mock(return_value=100.0)
    monkeypatch.setattr(circuit_breaker, "time", SimpleNamespace(monotonic=now, time=now))
    client = Mock()
    monkeypatch.setattr("httpx.Client", Mock(return_value=client))
    # Step the real worker's send callback manually to control the interval
    # between enqueue and delivery, including config changes and overflow.
    monkeypatch.setattr(AlertDispatcher, "_webhook_worker", lambda self: None)
    config = AlertConfig(
        webhook=WebhookConfig(enabled=True, url="https://example.invalid/alerts"),
        circuit_breaker_threshold=1,
        circuit_breaker_timeout=10,
    )
    dispatcher = AlertDispatcher(config, Mock(), alerts_dir=tmp_path)
    try:
        if dispatcher._webhook_thread is not None:
            dispatcher._webhook_thread.join(timeout=2)
        monkeypatch.setattr(AlertDispatcher, "ensure_webhook_worker", lambda self: True, raising=False)
        retry = Mock()
        monkeypatch.setattr(dispatcher, "_dispatch_with_retry", retry)
        _run_worker(dispatcher)
        send = retry.call_args.args[1]
        yield dispatcher, client, now, send
    finally:
        dispatcher.close()


def _alert(name):
    return Alert(
        alert_id=name, camera_id="cam", zone_id="default", severity=AlertSeverity.HIGH,
        timestamp=1_700_000_000.0, anomaly_score=0.97, frame_number=1,
    )


def test_cooldown_then_one_real_probe_recovers(webhook):
    dispatcher, client, now, send = webhook
    breaker = dispatcher._circuit_breaker
    queue = dispatcher._webhook_queue

    def while_probe_in_flight():
        assert breaker.state == CircuitState.HALF_OPEN
        dispatcher.dispatch(_alert("during"))
        assert queue.empty()

    probe_response = Mock()
    probe_response.raise_for_status.side_effect = while_probe_in_flight
    client.post.side_effect = [ConnectionError("offline"), probe_response, Mock()]
    dispatcher.dispatch(_alert("fail"))
    with pytest.raises(ConnectionError):
        send(queue.get_nowait())
    assert breaker.state == CircuitState.OPEN
    dispatcher.dispatch(_alert("cooldown"))
    assert queue.empty()

    now.return_value += 10
    dispatcher.dispatch(_alert("probe"))
    assert breaker.state == CircuitState.OPEN
    send(queue.get_nowait())
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0
    dispatcher.dispatch(_alert("after"))
    send(queue.get_nowait())
    assert [c.kwargs["headers"]["Idempotency-Key"] for c in client.post.call_args_list] == [
        "fail", "probe", "after",
    ]


def test_queue_full_and_disabled_delivery_do_not_spend_probe(webhook):
    dispatcher, client, now, send = webhook
    queue = dispatcher._webhook_queue
    breaker = dispatcher._circuit_breaker
    breaker.record_failure()
    now.return_value += 10
    queue.maxsize = 1
    queue.put_nowait({"alert_id": "queued"})
    dispatcher.dispatch(_alert("overflow"))
    assert breaker.state == CircuitState.OPEN
    queue.get_nowait()
    dispatcher.dispatch(_alert("disabled"))
    dispatcher._config.webhook.enabled = False
    send(queue.get_nowait())
    assert breaker.state == CircuitState.OPEN
    client.post.assert_not_called()
    dispatcher._config.webhook.enabled = True
    dispatcher.dispatch(_alert("retry"))
    send(queue.get_nowait())
    client.post.assert_called_once()
    assert breaker.state == CircuitState.CLOSED


def test_failed_probe_reopens_and_later_worker_retry_recovers(webhook):
    dispatcher, client, now, send = webhook
    breaker = dispatcher._circuit_breaker
    breaker.record_failure()
    now.return_value += 10
    dispatcher.dispatch(_alert("probe"))
    queued = dispatcher._webhook_queue.get_nowait()
    client.post.side_effect = [ConnectionError("still offline"), Mock()]
    with pytest.raises(ConnectionError):
        send(queued)
    assert breaker.state == CircuitState.OPEN
    failures = breaker.failure_count
    with pytest.raises(_CircuitBreakerOpenError):
        send(queued)
    assert breaker.failure_count == failures
    now.return_value += 10
    send(queued)
    assert breaker.state == CircuitState.CLOSED
    assert client.post.call_count == 2
