"""
SQLite Persistence Layer for the 3-Tier Behavioral Vault & History Dashboard.

Tracks:
1. Active Vault: Items quarantined in the 72-hour cooling-off countdown.
2. The Graveyard: Items abandoned/dismissed (aggregating Total Wealth Saved from Impulse Control).
3. Approved Capital: Items approved and purchased (active inventory).
"""

import sqlite3
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

DEFAULT_DB_PATH = "wishlist.db"


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Creates a database connection with dict-like row factory."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Initializes the cooling_off_items table if it does not already exist."""
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS cooling_off_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    item_price REAL NOT NULL,
                    importance_score INTEGER NOT NULL,
                    locked_at TEXT NOT NULL,
                    unlock_at TEXT NOT NULL,
                    status TEXT DEFAULT 'LOCKED', -- 'LOCKED', 'PURCHASED', 'DISMISSED'
                    notes TEXT,
                    resolved_at TEXT
                );
                """
            )
    finally:
        conn.close()


def add_item_to_cooling_off(
    item_name: str,
    category: str,
    item_price: float,
    importance_score: int,
    lock_hours: int = 72,
    notes: str = "",
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """
    Inserts a new item into the 72-hour cooling-off lock.
    """
    init_db(db_path)
    now = datetime.now()
    unlock_time = now + timedelta(hours=lock_hours)

    locked_at_str = now.strftime("%Y-%m-%d %H:%M:%S")
    unlock_at_str = unlock_time.strftime("%Y-%m-%d %H:%M:%S")

    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO cooling_off_items (
                    item_name, category, item_price, importance_score,
                    locked_at, unlock_at, status, notes
                ) VALUES (?, ?, ?, ?, ?, ?, 'LOCKED', ?);
                """,
                (
                    item_name.strip() or "Unnamed Item",
                    category,
                    float(item_price),
                    int(importance_score),
                    locked_at_str,
                    unlock_at_str,
                    notes,
                ),
            )
            return int(cursor.lastrowid)
    finally:
        conn.close()


def parse_item_row(r: sqlite3.Row, now: datetime) -> Dict[str, Any]:
    """Helper to convert database row to enriched dictionary with remaining time status."""
    unlock_time = datetime.strptime(r["unlock_at"], "%Y-%m-%d %H:%M:%S")
    diff = unlock_time - now
    is_expired = diff.total_seconds() <= 0

    if is_expired:
        time_remaining_str = "Cooldown Finished (0h 0m)"
    else:
        total_hours = int(diff.total_seconds() // 3600)
        minutes = int((diff.total_seconds() % 3600) // 60)
        time_remaining_str = f"{total_hours}h {minutes}m remaining"

    return {
        "id": r["id"],
        "item_name": r["item_name"],
        "category": r["category"],
        "item_price": float(r["item_price"]),
        "importance_score": int(r["importance_score"]),
        "locked_at": r["locked_at"],
        "unlock_at": r["unlock_at"],
        "status": r["status"],
        "notes": r["notes"] or "",
        "resolved_at": r["resolved_at"] if "resolved_at" in r.keys() else None,
        "is_expired": is_expired,
        "time_remaining_str": time_remaining_str,
    }


def get_all_wishlist_items(db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves all items regardless of status."""
    init_db(db_path)
    now = datetime.now()
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM cooling_off_items ORDER BY id DESC;")
        return [parse_item_row(r, now) for r in cursor.fetchall()]
    finally:
        conn.close()


def get_active_vault_items(db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Tier 1: Items currently ticking down or awaiting user decision."""
    init_db(db_path)
    now = datetime.now()
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM cooling_off_items WHERE status = 'LOCKED' ORDER BY id DESC;"
        )
        return [parse_item_row(r, now) for r in cursor.fetchall()]
    finally:
        conn.close()


def get_graveyard_items(db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Tier 2: Abandoned purchases representing prevented impulse buys."""
    init_db(db_path)
    now = datetime.now()
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM cooling_off_items WHERE status = 'DISMISSED' ORDER BY id DESC;"
        )
        return [parse_item_row(r, now) for r in cursor.fetchall()]
    finally:
        conn.close()


def get_approved_capital_items(db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Tier 3: Deliberately approved and purchased assets."""
    init_db(db_path)
    now = datetime.now()
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM cooling_off_items WHERE status = 'PURCHASED' ORDER BY id DESC;"
        )
        return [parse_item_row(r, now) for r in cursor.fetchall()]
    finally:
        conn.close()


def get_3tier_vault_metrics(db_path: str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Calculates summary KPIs across all 3 tiers of the vault."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()

        # Graveyard savings
        cursor.execute(
            "SELECT COUNT(*), COALESCE(SUM(item_price), 0.0) FROM cooling_off_items WHERE status = 'DISMISSED';"
        )
        graveyard_count, total_wealth_saved = cursor.fetchone()

        # Approved Capital deployed
        cursor.execute(
            "SELECT COUNT(*), COALESCE(SUM(item_price), 0.0) FROM cooling_off_items WHERE status = 'PURCHASED';"
        )
        approved_count, total_capital_deployed = cursor.fetchone()

        # Active in Vault
        cursor.execute(
            "SELECT COUNT(*), COALESCE(SUM(item_price), 0.0) FROM cooling_off_items WHERE status = 'LOCKED';"
        )
        active_count, active_locked_value = cursor.fetchone()

        return {
            "active_count": int(active_count),
            "active_locked_value": float(active_locked_value),
            "graveyard_count": int(graveyard_count),
            "total_wealth_saved": float(total_wealth_saved),
            "approved_count": int(approved_count),
            "total_capital_deployed": float(total_capital_deployed),
        }
    finally:
        conn.close()


def update_item_status(item_id: int, new_status: str, db_path: str = DEFAULT_DB_PATH) -> bool:
    """Updates status to 'PURCHASED' or 'DISMISSED' and timestamps the decision."""
    init_db(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE cooling_off_items
                SET status = ?, resolved_at = ?
                WHERE id = ?;
                """,
                (new_status, now_str, item_id),
            )
            return cursor.rowcount > 0
    finally:
        conn.close()


def delete_item(item_id: int, db_path: str = DEFAULT_DB_PATH) -> bool:
    """Deletes an item from the database."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM cooling_off_items WHERE id = ?;", (item_id,))
            return cursor.rowcount > 0
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    metrics = get_3tier_vault_metrics()
    print("[+] 3-Tier Vault Metrics:", metrics)
