import os
import openpyxl
import re
import sys

wb = openpyxl.load_workbook(os.path.join(os.path.dirname(__file__), "APCNF Y2R3-Y3R1.xlsx"), data_only=True)

# --- Survey sheet ---
ws = wb['survey']

# Find header row (row 1 typically)
headers = {}
for col_idx, cell in enumerate(ws[1], 1):
    if cell.value:
        headers[str(cell.value).strip().lower()] = col_idx

print("=== SURVEY SHEET HEADERS ===")
print(headers)
print()

# Map columns
type_col = headers.get('type', None)
name_col = headers.get('name', None)
label_col = None
# Try common label column names
for key in headers:
    if 'label' in key.lower():
        label_col = headers[key]
        print(f"Using label column: '{key}' (col {label_col})")
        break

if not label_col:
    print("WARNING: No label column found!")

print()
print("=" * 120)
print(f"{'Row':<6} {'Type':<35} {'Name':<40} Label")
print("=" * 120)

# Collect select list names referenced in these rows
referenced_lists = set()

for row_num in range(3223, 3411):  # 3223 to 3410 inclusive
    row = ws[row_num]
    type_val = ws.cell(row=row_num, column=type_col).value if type_col else ''
    name_val = ws.cell(row=row_num, column=name_col).value if name_col else ''
    label_val = ws.cell(row=row_num, column=label_col).value if label_col else ''

    type_str = str(type_val) if type_val else ''
    name_str = str(name_val) if name_val else ''
    label_str = str(label_val) if label_val else ''

    # Truncate label for display
    label_display = label_str[:80] + ('...' if len(label_str) > 80 else '')

    print(f"{row_num:<6} {type_str:<35} {name_str:<40} {label_display}")

    # Extract list names from select_one / select_multiple
    match = re.match(r'(select_one|select_multiple)\s+(\S+)', type_str, re.IGNORECASE)
    if match:
        referenced_lists.add(match.group(2))

print()
print("=" * 120)
print(f"\nReferenced choice lists ({len(referenced_lists)}):")
for l in sorted(referenced_lists):
    print(f"  - {l}")

# --- Choices sheet ---
print()
print("=" * 120)
print("CHOICES SHEET - Referenced lists")
print("=" * 120)

cs = wb['choices']

# Find choices headers
c_headers = {}
for col_idx, cell in enumerate(cs[1], 1):
    if cell.value:
        c_headers[str(cell.value).strip().lower()] = col_idx

print(f"Choices headers: {c_headers}")

list_col = c_headers.get('list_name', c_headers.get('list name', None))
cname_col = c_headers.get('name', c_headers.get('value', None))
clabel_col = None
for key in c_headers:
    if 'label' in key.lower():
        clabel_col = c_headers[key]
        break

print(f"Using: list_name={list_col}, name={cname_col}, label={clabel_col}")
print()

# Read all choices and filter
for list_name in sorted(referenced_lists):
    print(f"\n--- Choice list: {list_name} ---")
    print(f"  {'Name':<40} Label")
    print(f"  {'-'*40} {'-'*60}")
    found = False
    for row_num in range(2, cs.max_row + 1):
        ln = cs.cell(row=row_num, column=list_col).value
        if ln and str(ln).strip() == list_name:
            found = True
            cn = cs.cell(row=row_num, column=cname_col).value or ''
            cl = cs.cell(row=row_num, column=clabel_col).value or ''
            cl_str = str(cl)[:70] + ('...' if len(str(cl)) > 70 else '')
            print(f"  {str(cn):<40} {cl_str}")
    if not found:
        print(f"  (no choices found)")

wb.close()
print("\nDone.")
