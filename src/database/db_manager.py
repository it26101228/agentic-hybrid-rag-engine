import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

# Resolve D:\AI_Vault\agentic-hybrid-rag-engine cleanly regardless of where script runs
# (Why: prevents ModuleNotFoundError when running this file directly in terminal)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.schemas import ProductSchema

DEFAULT_DB_PATH = (
    Path("/tmp/tech_vault.db")
    if os.getenv("VERCEL")
    else PROJECT_ROOT / "data" / "tech_vault.db"
)


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection and ensure the parent folder exists."""
    target_path = Path(db_path)
    # Create data/ directory automatically if missing
    # (For what: avoids OperationalError: unable to open database file)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target_path))
    # Return rows accessible by column name instead of numeric index
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create the products table with SQL-level constraints if it does not exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS products (
            sku TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price_lkr REAL NOT NULL CHECK (price_lkr > 0),
            stock_qty INTEGER NOT NULL CHECK (stock_qty >= 0)
        );
        """
    )
    conn.commit()


def upsert_product(conn: sqlite3.Connection, product: ProductSchema) -> dict[str, Any]:
    """Insert a new validated product or update it if the SKU already exists."""
    # Parameterized query (?) blocks SQL injection and handles special characters safely
    conn.execute(
        """
        INSERT INTO products (sku, name, category, price_lkr, stock_qty)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(sku) DO UPDATE SET
            name = excluded.name,
            category = excluded.category,
            price_lkr = excluded.price_lkr,
            stock_qty = excluded.stock_qty;
        """,
        (
            product.sku,
            product.name,
            product.category,
            product.price_lkr,
            product.stock_qty,
        ),
    )
    conn.commit()
    return product.model_dump()


def get_product(conn: sqlite3.Connection, query: str) -> dict[str, Any] | None:
    """Find a single product by exact SKU, exact name, or partial name (case-insensitive)."""
    cleaned = query.strip().lower()
    # Bouncer: empty query must return None instead of matching '%%' (every row)
    if not cleaned:
        return None

    cursor = conn.execute(
        """
        SELECT sku, name, category, price_lkr, stock_qty
        FROM products
        WHERE LOWER(sku) = ?
           OR LOWER(name) = ?
           OR LOWER(name) LIKE ?
        ORDER BY
            CASE
                WHEN LOWER(sku) = ? THEN 1
                WHEN LOWER(name) = ? THEN 2
                ELSE 3
            END
        LIMIT 1;
        """,
        (cleaned, cleaned, f"%{cleaned}%", cleaned, cleaned),
    )
    row = cursor.fetchone()
    return dict(row) if row is not None else None


def list_all_products(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all products sorted alphabetically by SKU."""
    cursor = conn.execute(
        """
        SELECT sku, name, category, price_lkr, stock_qty
        FROM products
        ORDER BY sku ASC;
        """
    )
    return [dict(row) for row in cursor.fetchall()]


def seed_default_products(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Populate Tech Vault Sri Lanka's baseline inventory idempotently."""
    default_catalog = [
        ProductSchema(
            sku="MOU-001",
            name="Wireless Mouse",
            category="Peripherals",
            price_lkr=3500.0,
            stock_qty=25,
        ),
        ProductSchema(
            sku="MON-001",
            name="Gaming Monitor",
            category="Monitors",
            price_lkr=75000.0,
            stock_qty=10,
        ),
        ProductSchema(
            sku="KEY-001",
            name="Mechanical Keyboard",
            category="Peripherals",
            price_lkr=12500.0,
            stock_qty=15,
        ),
        ProductSchema(
            sku="LAP-001",
            name="Pro Workstation Laptop",
            category="Laptops",
            price_lkr=250000.0,
            stock_qty=5,
        ),
    ]

    saved_items: list[dict[str, Any]] = []
    for item in default_catalog:
        saved_items.append(upsert_product(conn, item))
    return saved_items


if __name__ == "__main__":
    # Import gate: runs only when executed directly, never when imported by tools.py
    conn = get_connection()
    try:
        init_db(conn)
        seed_default_products(conn)
        print(f"Database initialized at: {DEFAULT_DB_PATH}")
        for prod in list_all_products(conn):
            print(f" - {prod['sku']} | {prod['name']} | {prod['price_lkr']:,.2f} LKR | Stock: {prod['stock_qty']}")

        # Quick bouncer & lookup sanity check
        assert get_product(conn, "mouse") is not None, "Expected 'mouse' to match MOU-001"
        assert get_product(conn, "playstation") is None, "Expected 'playstation' to return None"
        assert get_product(conn, "   ") is None, "Expected blank query to return None"
        print("Sanity assertions passed (3/3).")
    finally:
        # Always close SQLite file handle on Windows to prevent file-lock issues
        conn.close()