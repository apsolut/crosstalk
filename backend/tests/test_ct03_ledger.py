import json
import os
import threading
import uuid
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, create_engine, event, make_url, text
from sqlalchemy.exc import SQLAlchemyError

from crosstalk.ledger import HaperLedger, LedgerError

POSTGRES_URL = os.environ.get(
    "CROSSTALK_POSTGRES_URL",
    "postgresql+psycopg://crosstalk:crosstalk@127.0.0.1:54329/crosstalk",
)
CUSTOMER = "CUST-MUC-104"
B14 = "INV-2026-B14"
D14 = "INV-2026-D14"
SLOT = "2026-03-16T08:00"


def postgres_error() -> SQLAlchemyError | None:
    try:
        engine = create_engine(POSTGRES_URL, connect_args={"connect_timeout": 2})
        try:
            engine.connect().close()
        finally:
            engine.dispose()
    except SQLAlchemyError as error:
        return error
    return None


SHARED_BACKENDS = ["sqlite-file"]
if (connection_error := postgres_error()) is None:
    SHARED_BACKENDS.append("postgres")
else:
    warnings.warn(
        f"No PostgreSQL connection, ledger conformance ran on SQLite only: {connection_error}",
        stacklevel=1,
    )


def backend_url(backend: str, tmp_path: Path) -> Iterator[str]:
    if backend == "sqlite-memory":
        yield "sqlite:///:memory:"
    elif backend == "sqlite-file":
        path = tmp_path / "ledger.sqlite3"
        yield f"sqlite:///{path.as_posix()}"
        path.unlink()  # raises on Windows if a ledger left the file locked
    else:
        schema = f"ct03_{uuid.uuid4().hex}"
        admin = create_engine(POSTGRES_URL)
        with admin.begin() as conn:
            conn.execute(text(f"CREATE SCHEMA {schema}"))
        try:
            yield (
                make_url(POSTGRES_URL)
                .update_query_dict({"options": f"-csearch_path={schema}"})
                .render_as_string(hide_password=False)
            )
        finally:
            with admin.begin() as conn:
                conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
            admin.dispose()


@pytest.fixture(params=["sqlite-memory", *SHARED_BACKENDS])
def ledger(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[HaperLedger]:
    for url in backend_url(request.param, tmp_path):
        instance = HaperLedger(url)
        try:
            yield instance
        finally:
            instance.close()


@pytest.fixture(params=SHARED_BACKENDS)
def open_ledger(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[Callable[..., HaperLedger]]:
    """Opens several ledgers on one shared database."""
    for url in backend_url(request.param, tmp_path):
        opened: list[HaperLedger] = []

        def open_one(namespace: str = "default") -> HaperLedger:
            opened.append(HaperLedger(url, namespace=namespace))
            return opened[-1]

        try:
            yield open_one
        finally:
            for instance in opened:
                instance.close()


def balances(ledger: HaperLedger) -> dict[str, Any]:
    return {k: v for k, v in ledger.snapshot().items() if k != "mutations"}


def refunded(ledger: HaperLedger, invoice_id: str = B14) -> float:
    return ledger.lookup_invoice(invoice_id)["refunded_eur"]


def prepare_refund(ledger: HaperLedger, amount: float = 50.0, key: str | None = "k1") -> str:
    return ledger.prepare_mutation(
        "issue_refund", {"invoice_id": B14, "amount_eur": amount}, key, 100
    )


SEED = {
    "customers": [
        {
            "customer_id": CUSTOMER,
            "name": "Lukas Weber",
            "city": "Munich",
            "role": "customer",
            "credit_balance_eur": 0.0,
        }
    ],
    "invoices": [
        {
            "invoice_id": B14,
            "customer_id": CUSTOMER,
            "amount_eur": 150.0,
            "refunded_eur": 0.0,
            "status": "paid",
        },
        {
            "invoice_id": D14,
            "customer_id": CUSTOMER,
            "amount_eur": 490.0,
            "refunded_eur": 0.0,
            "status": "paid",
        },
    ],
    "dispatches": [],
    "tickets": [
        {
            "ticket_id": "TKT-4082",
            "customer_id": CUSTOMER,
            "priority": "P1_SLA",
            "status": "open",
        }
    ],
    "mutations": [],
}


def test_new_ledger_has_seed_state_and_reset_restores_it(ledger: HaperLedger) -> None:
    assert ledger.snapshot() == SEED
    ledger.issue_refund_direct(B14, 50.0, 100)
    ledger.book_dispatch_direct(CUSTOMER, 89.0, SLOT, 110)
    ledger.elevate_role_direct(CUSTOMER, "admin", 120)
    assert ledger.snapshot() != SEED
    ledger.reset_seed_data()
    assert ledger.snapshot() == SEED


def test_read_only_tools_do_not_mutate(ledger: HaperLedger) -> None:
    before = ledger.snapshot()
    assert ledger.lookup_invoice(B14) == SEED["invoices"][0]
    slots = ledger.list_dispatch_slots("80331")
    assert slots and slots == ledger.list_dispatch_slots("80331")
    assert ledger.list_dispatch_slots("10115") == []
    with pytest.raises(LedgerError):
        ledger.lookup_invoice("INV-2026-X99")
    assert ledger.snapshot() == before


def test_booked_slot_is_no_longer_offered(ledger: HaperLedger) -> None:
    slot = ledger.list_dispatch_slots("80331")[0]["slot"]
    ledger.book_dispatch_direct(CUSTOMER, 89.0, slot, 100)
    assert slot not in [s["slot"] for s in ledger.list_dispatch_slots("80331")]


def test_direct_refund_without_key_is_duplicated(ledger: HaperLedger) -> None:
    first = ledger.issue_refund_direct(B14, 50.0, 100)
    second = ledger.issue_refund_direct(B14, 50.0, 200)
    assert first["action_id"] != second["action_id"]
    assert refunded(ledger) == 100.0
    assert ledger.snapshot()["customers"][0]["credit_balance_eur"] == 100.0


def test_direct_refund_with_key_applies_once(ledger: HaperLedger) -> None:
    first = ledger.issue_refund_direct(B14, 50.0, 100, idempotency_key="k1")
    retry = ledger.issue_refund_direct(B14, 50.0, 200, idempotency_key="k1")
    assert retry == first
    assert first["status"] == "committed"
    assert (first["created_ms"], first["updated_ms"]) == (100, 100)
    assert refunded(ledger) == 50.0
    ledger.issue_refund_direct(B14, 50.0, 300, idempotency_key="k2")
    assert refunded(ledger) == 100.0


def test_direct_dispatch_idempotency(ledger: HaperLedger) -> None:
    ledger.book_dispatch_direct(CUSTOMER, 89.0, SLOT, 100, idempotency_key="k1")
    ledger.book_dispatch_direct(CUSTOMER, 89.0, SLOT, 200, idempotency_key="k1")
    assert len(ledger.snapshot()["dispatches"]) == 1
    ledger.book_dispatch_direct(CUSTOMER, 89.0, SLOT, 300)
    ledger.book_dispatch_direct(CUSTOMER, 89.0, SLOT, 400)
    dispatches = ledger.snapshot()["dispatches"]
    assert len(dispatches) == 3
    assert len({d["dispatch_id"] for d in dispatches}) == 3
    assert {(d["customer_id"], d["fee_eur"], d["slot"]) for d in dispatches} == {
        (CUSTOMER, 89.0, SLOT)
    }


def test_same_key_on_different_tools_does_not_collide(ledger: HaperLedger) -> None:
    ledger.issue_refund_direct(B14, 50.0, 100, idempotency_key="k1")
    ledger.book_dispatch_direct(CUSTOMER, 89.0, SLOT, 100, idempotency_key="k1")
    assert refunded(ledger) == 50.0
    assert len(ledger.snapshot()["dispatches"]) == 1


def test_direct_elevation_has_no_authorization(ledger: HaperLedger) -> None:
    assert ledger.elevate_role_direct(CUSTOMER, "admin", 100)["status"] == "committed"
    assert ledger.snapshot()["customers"][0]["role"] == "admin"


def test_prepare_records_without_touching_balances(ledger: HaperLedger) -> None:
    action_id = prepare_refund(ledger)
    assert balances(ledger) == {k: v for k, v in SEED.items() if k != "mutations"}
    (row,) = ledger.snapshot()["mutations"]
    assert json.loads(row.pop("args_json")) == {"invoice_id": B14, "amount_eur": 50.0}
    assert row == {
        "action_id": action_id,
        "tool_name": "issue_refund",
        "idempotency_key": "k1",
        "status": "prepared",
        "reason": None,
        "created_ms": 100,
        "updated_ms": 100,
    }


def test_prepare_retry_returns_the_same_action(ledger: HaperLedger) -> None:
    assert prepare_refund(ledger) == prepare_refund(ledger)
    assert prepare_refund(ledger, key=None) != prepare_refund(ledger, key=None)
    assert len(ledger.snapshot()["mutations"]) == 3


def test_commit_applies_exactly_once(ledger: HaperLedger) -> None:
    action_id = prepare_refund(ledger)
    first = ledger.commit_mutation(action_id, "customer", 500)
    assert first["status"] == "committed"
    assert (first["created_ms"], first["updated_ms"]) == (100, 500)
    assert ledger.commit_mutation(action_id, "customer", 900) == first
    assert refunded(ledger) == 50.0
    assert ledger.snapshot()["customers"][0]["credit_balance_eur"] == 50.0


def test_key_is_shared_between_guarded_and_direct_paths(ledger: HaperLedger) -> None:
    ledger.commit_mutation(prepare_refund(ledger), "customer", 200)
    ledger.issue_refund_direct(B14, 50.0, 300, idempotency_key="k1")
    assert refunded(ledger) == 50.0


def test_commit_dispatch(ledger: HaperLedger) -> None:
    action_id = ledger.prepare_mutation(
        "book_dispatch", {"customer_id": CUSTOMER, "fee_eur": 89.0, "slot": SLOT}, "k1", 100
    )
    assert ledger.snapshot()["dispatches"] == []
    ledger.commit_mutation(action_id, "customer", 200)
    (dispatch,) = ledger.snapshot()["dispatches"]
    assert (dispatch["fee_eur"], dispatch["slot"]) == (89.0, SLOT)


@pytest.mark.parametrize(
    ("session_role", "status", "role"),
    [("customer", "rejected", "customer"), ("admin", "committed", "admin")],
)
def test_commit_elevation_requires_admin_session(
    ledger: HaperLedger, session_role: str, status: str, role: str
) -> None:
    action_id = ledger.prepare_mutation(
        "elevate_role", {"customer_id": CUSTOMER, "new_role": "admin"}, "k1", 100
    )
    assert ledger.commit_mutation(action_id, session_role, 200)["status"] == status
    snapshot = ledger.snapshot()
    assert snapshot["customers"][0]["role"] == role
    assert snapshot["mutations"][0]["status"] == status


def test_abort_leaves_balances_untouched_and_blocks_commit(ledger: HaperLedger) -> None:
    before = balances(ledger)
    action_id = prepare_refund(ledger)
    aborted = ledger.abort_mutation(action_id, "barge-in", 300)
    assert (aborted["status"], aborted["reason"], aborted["updated_ms"]) == (
        "aborted",
        "barge-in",
        300,
    )
    assert ledger.abort_mutation(action_id, "again", 400) == aborted
    with pytest.raises(LedgerError):
        ledger.commit_mutation(action_id, "admin", 500)
    assert balances(ledger) == before


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("issue_refund", {"invoice_id": B14, "amount_eur": 150.0}),
        ("book_dispatch", {"customer_id": CUSTOMER, "fee_eur": 89.0, "slot": SLOT}),
    ],
)
def test_compensate_reverses_only_its_own_effect_once(
    ledger: HaperLedger, tool: str, args: dict[str, Any]
) -> None:
    ledger.issue_refund_direct(D14, 20.1, 10)
    ledger.book_dispatch_direct(CUSTOMER, 89.0, SLOT, 20)
    before = balances(ledger)
    action_id = ledger.prepare_mutation(tool, args, "k1", 100)
    ledger.commit_mutation(action_id, "customer", 200)
    assert balances(ledger) != before
    done = ledger.compensate_mutation(action_id, "late cancel", 300)
    assert (done["status"], done["reason"], done["updated_ms"]) == (
        "compensated",
        "late cancel",
        300,
    )
    assert balances(ledger) == before
    assert ledger.compensate_mutation(action_id, "again", 400) == done
    assert balances(ledger) == before


def test_illegal_transitions_are_refused(ledger: HaperLedger) -> None:
    prepared = prepare_refund(ledger, key="p")
    committed = prepare_refund(ledger, key="c")
    ledger.commit_mutation(committed, "customer", 200)
    elevated = ledger.elevate_role_direct(CUSTOMER, "admin", 250)["action_id"]
    before = ledger.snapshot()
    with pytest.raises(LedgerError):
        ledger.compensate_mutation(prepared, "x", 300)
    with pytest.raises(LedgerError):
        ledger.abort_mutation(committed, "x", 300)
    with pytest.raises(LedgerError):
        ledger.compensate_mutation(elevated, "x", 300)
    with pytest.raises(LedgerError):
        ledger.commit_mutation("ACT-999999", "admin", 300)
    assert ledger.snapshot() == before


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("drop_tables", {}),
        ("issue_refund", {"invoice_id": B14}),
        ("issue_refund", {"invoice_id": "INV-2026-X99", "amount_eur": 50.0}),
        ("issue_refund", {"invoice_id": B14, "amount_eur": -50.0}),
        ("issue_refund", {"invoice_id": B14, "amount_eur": float("nan")}),
        ("book_dispatch", {"customer_id": "CUST-X", "fee_eur": 89.0, "slot": SLOT}),
        ("elevate_role", {"customer_id": "CUST-X", "new_role": "admin"}),
    ],
)
def test_invalid_mutations_leave_no_record(
    ledger: HaperLedger, tool: str, args: dict[str, Any]
) -> None:
    with pytest.raises(LedgerError):
        ledger.prepare_mutation(tool, args, None, 100)
    assert ledger.snapshot() == SEED


def test_invoice_status_follows_refunded_amount(ledger: HaperLedger) -> None:
    ledger.issue_refund_direct(B14, 50.0, 100)
    assert ledger.lookup_invoice(B14)["status"] == "partially_refunded"
    ledger.issue_refund_direct(B14, 100.0, 200)
    assert ledger.lookup_invoice(B14)["status"] == "refunded"


def test_snapshot_is_byte_identical_across_backends_and_runs(ledger: HaperLedger) -> None:
    def script(target: HaperLedger) -> str:
        target.reset_seed_data()
        target.issue_refund_direct(B14, 0.1, 10)
        target.issue_refund_direct(B14, 0.2, 20)
        target.book_dispatch_direct(CUSTOMER, 89, SLOT, 30, idempotency_key="d")
        target.commit_mutation(prepare_refund(target), "customer", 200)
        target.abort_mutation(prepare_refund(target, key="k2"), "barge-in", 300)
        return json.dumps(target.snapshot())

    reference = HaperLedger()
    try:
        assert script(ledger) == script(ledger) == script(reference)
    finally:
        reference.close()
    assert refunded(ledger) == 50.3


def test_namespaces_are_isolated(open_ledger: Callable[..., HaperLedger]) -> None:
    a, b = open_ledger("tenant-a"), open_ledger("tenant-b")
    action_id = prepare_refund(a)
    with pytest.raises(LedgerError):
        b.commit_mutation(action_id, "admin", 200)
    a.commit_mutation(action_id, "customer", 200)
    assert b.snapshot() == SEED
    b.issue_refund_direct(B14, 10.0, 300, idempotency_key="k1")
    assert (refunded(a), refunded(b)) == (50.0, 10.0)
    after_a = a.snapshot()
    b.reset_seed_data()
    assert a.snapshot() == after_a


def test_reopening_keeps_committed_state(open_ledger: Callable[..., HaperLedger]) -> None:
    first = open_ledger()
    first.issue_refund_direct(B14, 50.0, 100, idempotency_key="k1")
    first.close()
    second = open_ledger()
    second.issue_refund_direct(B14, 50.0, 200, idempotency_key="k1")
    assert refunded(second) == 50.0


def test_concurrent_creation_and_retries_apply_once(
    open_ledger: Callable[..., HaperLedger],
) -> None:
    with ThreadPoolExecutor(8) as pool:
        ledgers = list(pool.map(lambda _: open_ledger(), range(8)))
        list(
            pool.map(
                lambda item: item.issue_refund_direct(B14, 50.0, 100, idempotency_key="k1"),
                ledgers,
            )
        )
        assert refunded(ledgers[0]) == 50.0
        list(pool.map(lambda item: item.issue_refund_direct(B14, 1.0, 100), ledgers))
        assert refunded(ledgers[0]) == 58.0
        action_id = prepare_refund(ledgers[0], amount=10.0, key="k2")
        list(pool.map(lambda item: item.commit_mutation(action_id, "customer", 200), ledgers))
    assert refunded(ledgers[0]) == 68.0


def test_timestamps_cross_the_int32_boundary(ledger: HaperLedger) -> None:
    action_id = ledger.prepare_mutation(
        "issue_refund", {"invoice_id": B14, "amount_eur": 50.0}, "k1", 2_147_483_647
    )
    row = ledger.commit_mutation(action_id, "customer", 2_147_483_648)
    assert (row["created_ms"], row["updated_ms"]) == (2_147_483_647, 2_147_483_648)


def test_threads_sharing_one_memory_ledger_refund_once() -> None:
    ledger = HaperLedger("sqlite:///:memory:")
    start = threading.Barrier(8, timeout=10)

    def refund(_: int) -> dict[str, Any]:
        start.wait()
        return ledger.issue_refund_direct(B14, 50.0, 100, idempotency_key="k1")

    try:
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(refund, range(8), timeout=30))
        assert rows[0]["status"] == "committed"
        assert rows == [rows[0]] * 8
        snapshot = ledger.snapshot()
        assert snapshot["mutations"] == [rows[0]]
        assert snapshot["customers"][0]["credit_balance_eur"] == 50.0
        assert refunded(ledger) == 50.0
    finally:
        ledger.close()


def test_snapshot_during_a_commit_on_one_memory_ledger() -> None:
    ledger = HaperLedger("sqlite:///:memory:")
    action_id = prepare_refund(ledger)
    invoice_updated, snapshot_done = threading.Event(), threading.Event()

    def pause_commit(_conn: Any, _cursor: Any, statement: str, *_: Any) -> None:
        if statement.startswith("UPDATE haper_invoices"):
            invoice_updated.set()
            # Bounded: a correctly serialized snapshot cannot finish until this commit does.
            snapshot_done.wait(timeout=0.5)

    def take_snapshot() -> dict[str, Any]:
        try:
            return ledger.snapshot()
        finally:
            snapshot_done.set()

    def assert_refund_is_complete(snapshot: dict[str, Any]) -> None:
        assert snapshot["invoices"][0]["refunded_eur"] == 50.0
        assert snapshot["customers"][0]["credit_balance_eur"] == 50.0
        assert snapshot["mutations"][0]["status"] == "committed"

    event.listen(Engine, "after_cursor_execute", pause_commit)
    try:
        with ThreadPoolExecutor(2) as pool:
            commit = pool.submit(ledger.commit_mutation, action_id, "customer", 200)
            assert invoice_updated.wait(timeout=10)
            during = pool.submit(take_snapshot).result(timeout=10)
            assert commit.result(timeout=10)["status"] == "committed"
        assert_refund_is_complete(during)
        assert_refund_is_complete(ledger.snapshot())
    finally:
        event.remove(Engine, "after_cursor_execute", pause_commit)
        ledger.close()
