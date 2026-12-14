import csv

filename = input("Filename [dataset.csv]: ").strip() or "dataset.csv"
headers = [h.strip() for h in input("Headers (comma-separated): ").split(",")]

count = 0
with open(filename, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    f.flush()

    print("Enter rows (comma-separated). Type 'no' to stop:")
    while (line := input(f"Row {count + 1}: ").strip()).lower() != "no":
        row = [v.strip() for v in line.split(",")]
        if len(row) != len(headers):
            print(f"Expected {len(headers)} values.")
            continue
        writer.writerow(row)
        f.flush()
        count += 1

print(f"\nSaved {count} row(s) to {filename}")
with open(filename, encoding="utf-8") as f:
    print(f.read())
