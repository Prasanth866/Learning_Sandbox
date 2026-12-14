import csv
from datetime import date
from decimal import Decimal, InvalidOperation
import re

headers = [
    "Transaction_ID",
    "Customer_Name",
    "Customer_Email",
    "Product_Name",
    "Category",
    "Quantity",
    "Unit_Price",
    "Payment_Method",
    "Transaction_Date",
    "Total_Price",
]

filename = input("Filename [dataset.csv]: ").strip() or "dataset.csv"
transaction_ids = set()
count = 0

with open(filename, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    f.flush()

    print("Enter transaction details one at a time. Type 'no' at Transaction_ID to stop:")
    while True:
        transaction_id = input("Transaction_ID: ").strip()
        if transaction_id.lower() == "no":
            break
        if not transaction_id:
            print("Transaction_ID cannot be empty.")
            continue
        if transaction_id in transaction_ids:
            print("Transaction_ID must be unique.")
            continue

        customer_name = input("Customer_Name: ").strip()
        while not customer_name:
            print("Customer_Name cannot be empty.")
            customer_name = input("Customer_Name: ").strip()

        customer_email = input("Customer_Email: ").strip()
        while not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", customer_email):
            print("Customer_Email must be a valid email address.")
            customer_email = input("Customer_Email: ").strip()

        product_name = input("Product_Name: ").strip()
        while not product_name:
            print("Product_Name cannot be empty.")
            product_name = input("Product_Name: ").strip()

        category = input("Category: ").strip()
        while not category:
            print("Category cannot be empty.")
            category = input("Category: ").strip()

        while True:
            try:
                quantity = int(input("Quantity: ").strip())
            except ValueError:
                print("Quantity must be a whole number greater than 0.")
                continue
            if quantity > 0:
                break
            print("Quantity must be a whole number greater than 0.")

        while True:
            try:
                unit_price = Decimal(input("Unit_Price: ").strip())
            except InvalidOperation:
                print("Unit_Price must be a number greater than 0.")
                continue
            if unit_price.is_finite() and unit_price > 0:
                break
            print("Unit_Price must be a number greater than 0.")

        payment_method = input("Payment_Method: ").strip()
        while not payment_method:
            print("Payment_Method cannot be empty.")
            payment_method = input("Payment_Method: ").strip()

        while True:
            transaction_date_text = input("Transaction_Date (YYYY-MM-DD): ").strip()
            try:
                transaction_date = date.fromisoformat(transaction_date_text)
            except ValueError:
                print("Transaction_Date must use YYYY-MM-DD format.")
                continue
            if transaction_date.isoformat() == transaction_date_text:
                break
            print("Transaction_Date must use YYYY-MM-DD format.")

        total_price = quantity * unit_price
        writer.writerow(
            [
                transaction_id,
                customer_name,
                customer_email,
                product_name,
                category,
                quantity,
                format(unit_price, "f"),
                payment_method,
                transaction_date.isoformat(),
                format(total_price, "f"),
            ]
        )
        f.flush()
        transaction_ids.add(transaction_id)
        count += 1

        while True:
            another_record = input("Add another record? (yes/no): ").strip().lower()
            if another_record in ("yes", "no"):
                break
            print("Please enter yes or no.")
        if another_record == "no":
            break

print(f"\nSaved {count} row(s) to {filename}")
with open(filename, encoding="utf-8") as f:
    print(f.read())
