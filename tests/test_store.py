import pytest

from pathlib import Path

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
