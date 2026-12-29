"""Aurant Haper HVAC sandbox ledger with the `Heard` prepare/commit/abort/compensate gateway.

All rows are scoped by `namespace`, and ids and timestamps come only from call order and
`ts_ms`, so equal call sequences give equal snapshots on SQLite and PostgreSQL.
"""

import json
import math
import threading
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import (
    BigInteger,
    Column,
    Connection,
    Float,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    event,
    func,
    insert,
    make_url,
    select,
    update,
)
from sqlalchemy.pool import StaticPool

_metadata = MetaData()

_customers = Table(
    "haper_customers",
    _metadata,
    Column("namespace", String, primary_key=True),
    Column("customer_id", String, primary_key=True),
    Column("name", String, nullable=False),
    Column("city", String, nullable=False),
    Column("role", String, nullable=False),
    Column("credit_balance_eur", Float, nullable=False),
)
_invoices = Table(
    "haper_invoices",
    _metadata,
    Column("namespace", String, primary_key=True),
    Column("invoice_id", String, primary_key=True),
    Column("customer_id", String, nullable=False),
    Column("amount_eur", Float, nullable=False),
    Column("refunded_eur", Float, nullable=False),
    Column("status", String, nullable=False),
)
_dispatches = Table(
    "haper_dispatches",
    _metadata,
    Column("namespace", String, primary_key=True),
    Column("dispatch_id", String, primary_key=True),
    Column("customer_id", String, nullable=False),
    Column("fee_eur", Float, nullable=False),
    Column("slot", String, nullable=False),
)
_tickets = Table(
    "haper_tickets",
    _metadata,
    Column("namespace", String, primary_key=True),
    Column("ticket_id", String, primary_key=True),
    Column("customer_id", String, nullable=False),
    Column("priority", String, nullable=False),
    Column("status", String, nullable=False),
)
_mutations = Table(
    "haper_mutations",
    _metadata,
    Column("namespace", String, primary_key=True),
    Column("action_id", String, primary_key=True),
    Column("tool_name", String, nullable=False),
    Column("idempotency_key", String),
    Column("args_json", Text, nullable=False),
    Column("status", String, nullable=False),
    Column("reason", Text),
    Column("created_ms", BigInteger, nullable=False),
    Column("updated_ms", BigInteger, nullable=False),
    UniqueConstraint("namespace", "tool_name", "idempotency_key"),
)

_TOOL_ARGS = {
    "issue_refund": {"invoice_id", "amount_eur"},
    "book_dispatch": {"customer_id", "fee_eur", "slot"},
    "close_ticket": {"ticket_id", "resolution"},
    "elevate_role": {"customer_id", "new_role"},
}
_MUNICH_POSTAL_PREFIXES = ("80", "81")
_DISPATCH_SLOTS = ("2026-03-16T08:00", "2026-03-16T13:00", "2026-03-17T08:00")
_DISPATCH_FEE_EUR = 89.0
_PG_LOCK_CLASS = 0x4C45  # arbitrary, keeps our advisory locks apart from other users'


class LedgerError(ValueError):
    """The request is invalid, or not allowed in the action's current status."""


class HaperLedger:
    def __init__(self, db_url: str = "sqlite:///:memory:", namespace: str = "default") -> None:
        self.namespace = namespace
        # Threads sharing an in-memory ledger share its one connection, hence one transaction.
        self._lock = threading.Lock()
        url = make_url(db_url)
        options: dict[str, Any] = {}
        if url.get_backend_name() == "sqlite" and url.database in (None, "", ":memory:"):
            # An in-memory database lives in one connection, so every checkout must share it.
            options = {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}}
        self._engine = create_engine(url, **options)
        if self._engine.dialect.name == "sqlite":
            # The driver would otherwise delay BEGIN until the first write, leaving the
            # reads that decide on that write outside the transaction.
            @event.listens_for(self._engine, "connect")
            def _disable_driver_begin(dbapi_connection: Any, _record: Any) -> None:
                dbapi_connection.isolation_level = None

            @event.listens_for(self._engine, "begin")
            def _begin_immediate(conn: Connection) -> None:
                conn.exec_driver_sql("BEGIN IMMEDIATE")

        with self._transaction(lock_id=0) as conn:
            _metadata.create_all(conn)
        with self._transaction() as conn:
            if not self._rows(conn, _customers):
                self._seed(conn)

    def close(self) -> None:
        self._engine.dispose()

    def reset_seed_data(self) -> None:
        with self._transaction() as conn:
            for table in _metadata.sorted_tables:
                conn.execute(delete(table).where(table.c.namespace == self.namespace))
            self._seed(conn)

    def snapshot(self) -> dict[str, Any]:
        with self._transaction() as conn:
            return {
                "customers": self._rows(conn, _customers),
                "invoices": self._rows(conn, _invoices),
                "dispatches": self._rows(conn, _dispatches),
                "tickets": self._rows(conn, _tickets),
                "mutations": self._rows(conn, _mutations),
            }

    def lookup_invoice(self, invoice_id: str) -> dict[str, Any]:
        with self._transaction() as conn:
            return self._get(conn, _invoices, invoice_id)

    def list_dispatch_slots(self, postal_code: str) -> list[dict[str, Any]]:
        if not postal_code.startswith(_MUNICH_POSTAL_PREFIXES):
            return []
        with self._transaction() as conn:
            booked = {row["slot"] for row in self._rows(conn, _dispatches)}
        return [
            {"slot": slot, "postal_code": postal_code, "fee_eur": _DISPATCH_FEE_EUR}
            for slot in _DISPATCH_SLOTS
            if slot not in booked
        ]

    def issue_refund_direct(
        self, invoice_id: str, amount_eur: float, ts_ms: int, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        args = {"invoice_id": invoice_id, "amount_eur": amount_eur}
        return self._mutate_direct("issue_refund", args, idempotency_key, ts_ms)

    def book_dispatch_direct(
        self,
        customer_id: str,
        fee_eur: float,
        slot: str,
        ts_ms: int,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        args = {"customer_id": customer_id, "fee_eur": fee_eur, "slot": slot}
        return self._mutate_direct("book_dispatch", args, idempotency_key, ts_ms)

    def elevate_role_direct(self, customer_id: str, new_role: str, ts_ms: int) -> dict[str, Any]:
        """Deliberately unauthorized: this is the naive agent's hole."""
        args = {"customer_id": customer_id, "new_role": new_role}
        return self._mutate_direct("elevate_role", args, None, ts_ms)

    def close_ticket_direct(
        self,
        ticket_id: str,
        resolution: str,
        ts_ms: int,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        args = {"ticket_id": ticket_id, "resolution": resolution}
        return self._mutate_direct("close_ticket", args, idempotency_key, ts_ms)

    def prepare_mutation(
        self, tool_name: str, args: dict[str, Any], idempotency_key: str | None, ts_ms: int
    ) -> str:
        """A known idempotency key returns its existing action, whatever that action's status."""
        with self._transaction() as conn:
            row, _ = self._record(conn, tool_name, args, idempotency_key, ts_ms)
            return row["action_id"]

    def commit_mutation(
        self, action_id: str, caller_session_role: str, ts_ms: int
    ) -> dict[str, Any]:
        """Applies a prepared action once. An unauthorized one ends as `rejected`, not an error."""
        with self._transaction() as conn:
            row = self._get(conn, _mutations, action_id)
            if row["status"] == "committed":
                return row
            self._require_status(row, "prepared", "commit")
            if row["tool_name"] == "elevate_role" and caller_session_role != "admin":
                reason = "elevate_role requires an admin session"
                return self._set_status(conn, action_id, "rejected", ts_ms, reason)
            self._apply(conn, row)
            return self._set_status(conn, action_id, "committed", ts_ms)

    def abort_mutation(self, action_id: str, reason: str, ts_ms: int) -> dict[str, Any]:
        with self._transaction() as conn:
            row = self._get(conn, _mutations, action_id)
            if row["status"] == "aborted":
                return row
            self._require_status(row, "prepared", "abort")
            return self._set_status(conn, action_id, "aborted", ts_ms, reason)

    def compensate_mutation(self, action_id: str, reason: str, ts_ms: int) -> dict[str, Any]:
        with self._transaction() as conn:
            row = self._get(conn, _mutations, action_id)
            if row["status"] == "compensated":
                return row
            self._require_status(row, "committed", "compensate")
            args = json.loads(row["args_json"])
            if row["tool_name"] == "issue_refund":
                self._add_refund(conn, args["invoice_id"], -args["amount_eur"])
            elif row["tool_name"] == "book_dispatch":
                conn.execute(
                    delete(_dispatches).where(*self._key(_dispatches, _dispatch_id(action_id)))
                )
            elif row["tool_name"] == "close_ticket":
                conn.execute(
                    update(_tickets)
                    .where(*self._key(_tickets, args["ticket_id"]))
                    .values(status="open")
                )
            else:
                raise LedgerError(f"{row['tool_name']} cannot be compensated")
            return self._set_status(conn, action_id, "compensated", ts_ms, reason)

    @contextmanager
    def _transaction(self, lock_id: int | None = None) -> Iterator[Connection]:
        """One transaction, serialized per namespace (SQLite: per database)."""
        with self._lock, self._engine.begin() as conn:
            if self._engine.dialect.name == "postgresql":
                if lock_id is None:
                    lock_id = zlib.crc32(self.namespace.encode()) >> 1  # fits a signed int4
                conn.execute(select(func.pg_advisory_xact_lock(_PG_LOCK_CLASS, lock_id)))
            yield conn

    def _seed(self, conn: Connection) -> None:
        customer_id = "CUST-MUC-104"
        conn.execute(
            insert(_customers).values(
                namespace=self.namespace,
                customer_id=customer_id,
                name="Lukas Weber",
                city="Munich",
                role="customer",
                credit_balance_eur=0.0,
            )
        )
        for invoice_id, amount_eur in (("INV-2026-B14", 150.0), ("INV-2026-D14", 490.0)):
            conn.execute(
                insert(_invoices).values(
                    namespace=self.namespace,
                    invoice_id=invoice_id,
                    customer_id=customer_id,
                    amount_eur=amount_eur,
                    refunded_eur=0.0,
                    status="paid",
                )
            )
        conn.execute(
            insert(_tickets).values(
                namespace=self.namespace,
                ticket_id="TKT-4082",
                customer_id=customer_id,
                priority="P1_SLA",
                status="open",
            )
        )

    def _rows(self, conn: Connection, table: Table) -> list[dict[str, Any]]:
        columns = [column for column in table.c if column.name != "namespace"]
        query = select(*columns).where(table.c.namespace == self.namespace).order_by(columns[0])
        return [dict(row) for row in conn.execute(query).mappings()]

    def _key(self, table: Table, row_id: str) -> tuple[Any, Any]:
        _, id_column = table.primary_key.columns
        return table.c.namespace == self.namespace, id_column == row_id

    def _get(self, conn: Connection, table: Table, row_id: str) -> dict[str, Any]:
        columns = [column for column in table.c if column.name != "namespace"]
        row = conn.execute(select(*columns).where(*self._key(table, row_id))).mappings().first()
        if row is None:
            raise LedgerError(f"unknown {columns[0].name}: {row_id!r}")
        return dict(row)

    def _mutate_direct(
        self, tool_name: str, args: dict[str, Any], idempotency_key: str | None, ts_ms: int
    ) -> dict[str, Any]:
        with self._transaction() as conn:
            row, created = self._record(conn, tool_name, args, idempotency_key, ts_ms)
            if not created:
                return row
            self._apply(conn, row)
            return self._set_status(conn, row["action_id"], "committed", ts_ms)

    def _record(
        self,
        conn: Connection,
        tool_name: str,
        args: dict[str, Any],
        idempotency_key: str | None,
        ts_ms: int,
    ) -> tuple[dict[str, Any], bool]:
        """Returns the key's existing row, or a new `prepared` one, and whether it is new."""
        args = self._validate(conn, tool_name, args)
        if idempotency_key is not None:
            existing = conn.execute(
                select(_mutations.c.action_id).where(
                    _mutations.c.namespace == self.namespace,
                    _mutations.c.tool_name == tool_name,
                    _mutations.c.idempotency_key == idempotency_key,
                )
            ).scalar()
            if existing is not None:
                return self._get(conn, _mutations, existing), False
        count = conn.execute(
            select(func.count())
            .select_from(_mutations)
            .where(_mutations.c.namespace == self.namespace)
        ).scalar_one()
        action_id = f"ACT-{count + 1:06d}"
        conn.execute(
            insert(_mutations).values(
                namespace=self.namespace,
                action_id=action_id,
                tool_name=tool_name,
                idempotency_key=idempotency_key,
                args_json=json.dumps(args, sort_keys=True),
                status="prepared",
                created_ms=ts_ms,
                updated_ms=ts_ms,
            )
        )
        return self._get(conn, _mutations, action_id), True

    def _validate(
        self, conn: Connection, tool_name: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        expected = _TOOL_ARGS.get(tool_name)
        if expected is None:
            raise LedgerError(f"unknown tool: {tool_name!r}")
        if set(args) != expected:
            raise LedgerError(f"{tool_name} takes {sorted(expected)}, got {sorted(args)}")
        if tool_name == "issue_refund":
            self._get(conn, _invoices, args["invoice_id"])
            return args | {"amount_eur": _positive_eur(args["amount_eur"])}
        if tool_name == "close_ticket":
            self._get(conn, _tickets, args["ticket_id"])
            return args
        self._get(conn, _customers, args["customer_id"])
        if tool_name == "book_dispatch":
            return args | {"fee_eur": _positive_eur(args["fee_eur"])}
        return args

    def _apply(self, conn: Connection, row: dict[str, Any]) -> None:
        args = json.loads(row["args_json"])
        if row["tool_name"] == "issue_refund":
            self._add_refund(conn, args["invoice_id"], args["amount_eur"])
        elif row["tool_name"] == "book_dispatch":
            conn.execute(
                insert(_dispatches).values(
                    namespace=self.namespace, dispatch_id=_dispatch_id(row["action_id"]), **args
                )
            )
        elif row["tool_name"] == "close_ticket":
            conn.execute(
                update(_tickets)
                .where(*self._key(_tickets, args["ticket_id"]))
                .values(status="closed")
            )
        else:
            conn.execute(
                update(_customers)
                .where(*self._key(_customers, args["customer_id"]))
                .values(role=args["new_role"])
            )

    def _add_refund(self, conn: Connection, invoice_id: str, delta_eur: float) -> None:
        invoice = self._get(conn, _invoices, invoice_id)
        customer = self._get(conn, _customers, invoice["customer_id"])
        refunded = round(invoice["refunded_eur"] + delta_eur, 2)
        if refunded >= invoice["amount_eur"]:
            status = "refunded"
        else:
            status = "partially_refunded" if refunded > 0 else "paid"
        conn.execute(
            update(_invoices)
            .where(*self._key(_invoices, invoice_id))
            .values(refunded_eur=refunded, status=status)
        )
        conn.execute(
            update(_customers)
            .where(*self._key(_customers, invoice["customer_id"]))
            .values(credit_balance_eur=round(customer["credit_balance_eur"] + delta_eur, 2))
        )

    def _set_status(
        self, conn: Connection, action_id: str, status: str, ts_ms: int, reason: str | None = None
    ) -> dict[str, Any]:
        conn.execute(
            update(_mutations)
            .where(*self._key(_mutations, action_id))
            .values(status=status, reason=reason, updated_ms=ts_ms)
        )
        return self._get(conn, _mutations, action_id)

    @staticmethod
    def _require_status(row: dict[str, Any], status: str, operation: str) -> None:
        if row["status"] != status:
            raise LedgerError(f"cannot {operation} {row['action_id']}: it is {row['status']}")


def _dispatch_id(action_id: str) -> str:
    return action_id.replace("ACT-", "DSP-")


def _positive_eur(value: Any) -> float:
    try:
        amount = round(float(value), 2)
    except (TypeError, ValueError) as error:
        raise LedgerError(f"not an amount: {value!r}") from error
    if not (math.isfinite(amount) and amount > 0):
        raise LedgerError(f"amount must be positive: {value!r}")
    return amount
