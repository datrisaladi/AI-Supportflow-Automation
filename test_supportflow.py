# ==========================================================
# Test Script to Verify Supportflow Automation System
# ==========================================================

import os
import sqlite3
import builtins
from main import app, initialize_database, retrieve_customer_history

def seed_test_database():
    """Seed the database with test records to verify memory recall."""
    initialize_database()
    db_path = "database/memory.db"
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Clean previous test entries to ensure clean run
    cursor.execute("DELETE FROM conversations WHERE customer_name = 'David'")
    cursor.execute("DELETE FROM conversations WHERE customer_name = 'Munni'")
    
    # Insert a support query (non-Memory) for David
    cursor.execute("""
        INSERT INTO conversations (customer_name, customer_query, department, response)
        VALUES (?, ?, ?, ?)
    """, (
        "David",
        "What is the Professional Plan price?",
        "Sales",
        "The Professional Plan is priced at Rs.1499 per month. Best regards,\n\nABC Technologies Support Team"
    ))
    
    conn.commit()
    conn.close()
    print("Database seeded for customer 'David'.")

def run_tests():
    # Mock builtins.input to automatically answer "yes" to approval prompts
    original_input = builtins.input
    builtins.input = lambda *args, **kwargs: "yes"
    
    try:
        # 1. Seed database
        seed_test_database()
        
        # 2. Test queries list (All 5 queries from demonstration + 1 dynamic name verification)
        test_cases = [
            # Query 1: Sales query
            {"name": "David", "query": "What are the pricing plans available for your software?"},
            # Query 2: Account query
            {"name": "David", "query": "I forgot my account password."},
            # Query 3: Technical query
            {"name": "David", "query": "My application crashes whenever I upload a file."},
            # Query 4: Billing Query (requires Human Approval)
            {"name": "David", "query": "I need a refund for my annual subscription."},
            # Query 5: Memory Query (should bypass routing, RAG, approval, supervisor)
            {"name": "David", "query": "What was my previous support issue?"},
            # Query 6: Dynamic Name verification
            {"name": "Munni", "query": "What are the pricing plans available for your software?"}
        ]
        
        print("\n--- Running Programmatic Graph Verification ---")
        
        for i, tc in enumerate(test_cases, 1):
            print(f"\n============================================================")
            print(f"Test Case {i}: {tc['name']} - '{tc['query']}'")
            print(f"============================================================")
            
            initial_state = {
                "customer_name": tc["name"],
                "customer_query": tc["query"],
                "intent": "",
                "department": "",
                "retrieved_context": "",
                "approval_required": False,
                "approval_status": "",
                "previous_issue": "",
                "final_response": ""
            }
            
            result = app.invoke(initial_state)
            
            print("\n[Final Response Output]")
            print(result["final_response"])
            print("============================================================\n")
            
    finally:
        # Restore original input function
        builtins.input = original_input

if __name__ == "__main__":
    run_tests()
