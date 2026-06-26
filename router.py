# ==========================================================
# Router Module
# Task 3: Intent Classification
# Task 4: Conditional Routing
# ==========================================================

from config import llm


# ----------------------------------------------------------
# Task 3: Intent Classification
# ----------------------------------------------------------

def classify_intent(customer_query):
    """
    Classify the customer query into one of the support
    departments using the LLM.
    """

    prompt = f"""
You are an AI Intent Classifier.

Classify the customer query into ONLY ONE of these categories:

- Sales
- Technical
- Billing
- Account
- Memory

Rules:
- Pricing, subscription plans, product details → Sales
- Login issues, crashes, installation, errors → Technical
- Invoice, payment, refund → Billing
- Password reset, profile update, account activation/deactivation → Account
- Questions asking about previous conversations or support history → Memory

Return ONLY the category name.

Customer Query:
{customer_query}
"""

    response = llm.invoke(prompt)

    return response.content.strip()


# ----------------------------------------------------------
# Task 4: Conditional Routing
# ----------------------------------------------------------

def route_department(intent):
    """
    Route the classified intent to the correct department.
    """

    routes = {
        "Sales": "sales_agent",
        "Technical": "technical_agent",
        "Billing": "billing_agent",
        "Account": "account_agent",
        "Memory": "memory_recall"
    }

    return routes.get(intent, "sales_agent")


# ----------------------------------------------------------
# Test
# ----------------------------------------------------------

if __name__ == "__main__":

    while True:

        query = input("\nCustomer Query : ")

        if query.lower() == "exit":
            break

        intent = classify_intent(query)

        print(f"\nIntent      : {intent}")

        print(f"Next Node   : {route_department(intent)}")