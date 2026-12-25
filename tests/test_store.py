from pathlib import Path

import pytest

from app.store import Store

ORDERS = Path(__file__).resolve().parent.parent / "sample_data" / "orders.csv"


def test_orders_import_by_column_name_not_position(tmp_path):
    csv_path = tmp_path / "orders.csv"
    # Shopify-style export: different column order, an extra column, a BOM and padded header names
    csv_path.write_text("\ufeffEmail ,Order_ID,status,Customer note,carrier,tracking\n"
                        "jo@example.com,NB-20001,shipped,leave at door,DHL,JD0001\n", encoding="utf-8")
    order = Store(":memory:", csv_path).lookup_order("NB-20001", "jo@example.com")
    assert order["status"] == "shipped" and order["carrier"] == "DHL" and order["tracking"] == "JD0001"
    assert order["eta"] == ""  # a missing optional column is just empty


@pytest.mark.parametrize("content, message", [
    ("order_id,status\nNB-1,shipped\n", "missing column(s) email"),
    ("order_id,email,status\n,a@example.com,shipped\n", "line 2 needs an order_id"),
    ("order_id,email,status,total_usd\nNB-1,a@example.com,shipped,twelve\n", "total_usd is not a number"),
])
def test_bad_order_exports_are_reported(tmp_path, content, message):
    csv_path = tmp_path / "orders.csv"
    csv_path.write_text(content)
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        Store(":memory:", csv_path)


def test_concurrent_requests_share_the_store_safely():
    from concurrent.futures import ThreadPoolExecutor

    from app.store import Store
    store = Store(":memory:", ORDERS)

    def work(i):
        tid = store.create_ticket(f"s{i}", "handoff", "help", "customer: help", email=f"c{i}@example.com")
        store.update_open_ticket(tid, "customer: help\ncustomer: still there?")
        assert store.lookup_order("NB-10421", "maria@example.com")
        return tid

    with ThreadPoolExecutor(16) as pool:
        ids = list(pool.map(work, range(400)))
    assert len(set(ids)) == 400 and len(store.tickets(limit=1000)) == 400


def test_restart_with_a_new_export_drops_orders_that_left_it(tmp_path):
    db = str(tmp_path / "support.db")
    v1, v2 = tmp_path / "v1.csv", tmp_path / "v2.csv"
    v1.write_text("order_id,email,status\nNB-1,a@x.com,shipped\nNB-2,b@x.com,processing\n", encoding="utf-8")
    v2.write_text("order_id,email,status\nNB-1,a@x.com,delivered\n", encoding="utf-8")
    first = Store(db, v1)
    ticket = first.create_ticket("s1", "handoff", "help", "transcript")
    first.db.close()

    second = Store(db, v2)
    assert second.lookup_order("NB-2", "b@x.com") is None
    assert second.lookup_order("NB-1", "a@x.com")["status"] == "delivered"
    assert [t["id"] for t in second.tickets()] == [ticket]


def test_a_broken_export_leaves_the_loaded_orders_alone(tmp_path):
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    good.write_text("order_id,email,status\nNB-1,a@x.com,shipped\n", encoding="utf-8")
    bad.write_text("order_id,email,status\n,a@x.com,shipped\n", encoding="utf-8")
    store = Store(":memory:", good)
    with pytest.raises(ValueError):
        store.load_orders(bad)
    assert store.lookup_order("NB-1", "a@x.com") is not None


def test_money_with_symbols_and_blank_spreadsheet_rows(tmp_path):
    csv_file = tmp_path / "orders.csv"
    csv_file.write_text(
        'order_id,email,status,total_usd\nA-1,a@x.com,shipped,"$1,234.50"\nA-2,b@x.com,shipped,99 USD\n,,,\n'
    )
    s = Store(orders_csv=csv_file)
    assert s.lookup_order("A-1", "a@x.com")["total_usd"] == 1234.5
    assert s.lookup_order("A-2", "b@x.com")["total_usd"] == 99.0


def test_orders_resaved_from_excel_on_windows(tmp_path):
    csv_file = tmp_path / "orders.csv"
    csv_file.write_bytes("order_id,email,status,items\nA-9,zoe@x.com,shipped,Café blend\n".encode("cp1252"))
    s = Store(orders_csv=csv_file)
    assert s.lookup_order("A-9", "zoe@x.com")["items"] == "Café blend"
