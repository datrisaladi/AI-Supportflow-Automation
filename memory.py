# ==========================================================
# SQLite Memory Module
# Task 7: Store and Retrieve Customer Conversations
# ==========================================================

import os
import sqlite3

DATABASE_NAME = "database/memory.db"


# ----------------------------------------------------------
# Create Database and Table
# ----------------------------------------------------------

def initialize_database():
    # Ensure directory exists before connecting
    os.makedirs(os.path.dirname(DATABASE_NAME), exist_ok=True)
    conn = sqlite3.connect(DATABASE_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_name TEXT,
            customer_query TEXT,
            department TEXT,
            response TEXT
        )
    """)

    conn.commit()
    conn.close()


# ----------------------------------------------------------
# Save Conversation
# ----------------------------------------------------------

def save_conversation(customer_name, customer_query, department, response):
    conn = sqlite3.connect(DATABASE_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO conversations
        (customer_name, customer_query, department, response)
        VALUES (?, ?, ?, ?)
    """, (customer_name, customer_query, department, response))

    conn.commit()
    conn.close()


# ----------------------------------------------------------
# Retrieve Previous Issue
# ----------------------------------------------------------

def get_previous_issue(customer_name):
    conn = sqlite3.connect(DATABASE_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT customer_query
        FROM conversations
        WHERE customer_name = ?
        ORDER BY id DESC
        LIMIT 1
    """, (customer_name,))

    result = cursor.fetchone()

    conn.close()

    if result:
        return result[0]

    return "No previous support issue found."


# ----------------------------------------------------------
# Test
# ----------------------------------------------------------

if __name__ == "__main__":
    initialize_database()

    print("Database created successfully!")