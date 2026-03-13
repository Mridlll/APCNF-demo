import os
import openpyxl
import re
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

wb = openpyxl.load_workbook(os.path.join(os.path.dirname(__file__), "APCNF Y2R3-Y3R1.xlsx"))

# --- CHOICES SHEET ---
print("=" * 80)
print("CHOICES SHEET - Selected List Names")
print("=" * 80)

choices_ws = wb["choices"]
# Get headers
headers = [cell.value for cell in choices_ws[1]]
print(f"Choices sheet headers: {headers}")
print()

# Find column indices
list_name_col = headers.index("list_name") if "list_name" in headers else None
# ODK XLS forms may use "name" or "value" for the choice value column
name_col = None
for candidate in ["name", "value"]:
    if candidate in headers:
        name_col = headers.index(candidate)
        break

# Try common label column names
label_col = None
for candidate in ["label", "label::English", "label::english", "label::English (en)"]:
    if candidate in headers:
        label_col = headers.index(candidate)
        break
# If no exact match, find first column starting with "label"
if label_col is None:
    for i, h in enumerate(headers):
        if h and str(h).lower().startswith("label"):
            label_col = i
            break

print(f"list_name col: {list_name_col}, name col: {name_col}, label col: {label_col}")
if label_col is not None:
    print(f"Label column header: {headers[label_col]}")
print()

# Collect all choices by list_name
all_choices = {}
for row in choices_ws.iter_rows(min_row=2, values_only=True):
    ln = row[list_name_col] if list_name_col is not None else None
    if ln:
        ln = str(ln).strip()
        if ln not in all_choices:
            all_choices[ln] = []
        n = row[name_col] if name_col is not None else ""
        l = row[label_col] if label_col is not None else ""
        all_choices[ln].append((str(n) if n is not None else "", str(l) if l is not None else ""))

target_lists = ["pmdsuse", "pmds_months", "cropcat", "nf_kgcrop"]

for tl in target_lists:
    print(f"\n{'─' * 60}")
    print(f"List: {tl}")
    print(f"{'─' * 60}")
    if tl in all_choices:
        for name, label in all_choices[tl]:
            print(f"  {name:30s} | {label}")
    else:
        # Try case-insensitive
        found = False
        for k in all_choices:
            if k.lower() == tl.lower():
                print(f"  (matched as '{k}')")
                for name, label in all_choices[k]:
                    print(f"  {name:30s} | {label}")
                found = True
                break
        if not found:
            print(f"  *** NOT FOUND in choices sheet ***")
            # Show similar names
            similar = [k for k in all_choices if tl[:4].lower() in k.lower()]
            if similar:
                print(f"  Similar list names: {similar}")

# --- SURVEY SHEET: rows 660-720 to find referenced choice lists ---
print("\n\n" + "=" * 80)
print("SURVEY SHEET - Rows 660-720: Referenced choice lists")
print("=" * 80)

survey_ws = wb["survey"]
survey_headers = [cell.value for cell in survey_ws[1]]
print(f"Survey sheet headers (first 10): {survey_headers[:10]}")

type_col_s = survey_headers.index("type") if "type" in survey_headers else None
name_col_s = survey_headers.index("name") if "name" in survey_headers else None

# Find label column in survey
label_col_s = None
for candidate in ["label", "label::English", "label::english", "label::English (en)"]:
    if candidate in survey_headers:
        label_col_s = survey_headers.index(candidate)
        break
if label_col_s is None:
    for i, h in enumerate(survey_headers):
        if h and str(h).lower().startswith("label"):
            label_col_s = i
            break

print(f"type col: {type_col_s}, name col: {name_col_s}, label col: {label_col_s}")
if label_col_s is not None:
    print(f"Label column header: {survey_headers[label_col_s]}")
print()

# Extract choice list references from rows 660-720
referenced_lists = set()
for row_num in range(660, 721):
    row = [survey_ws.cell(row=row_num, column=c+1).value for c in range(len(survey_headers))]
    type_val = row[type_col_s] if type_col_s is not None else None
    if type_val and ("select_one" in str(type_val) or "select_multiple" in str(type_val)):
        # Extract list name from "select_one listname" or "select_multiple listname"
        parts = str(type_val).strip().split()
        if len(parts) >= 2:
            list_ref = parts[1]
            referenced_lists.add(list_ref)
            name_val = row[name_col_s] if name_col_s is not None else ""
            label_val = row[label_col_s] if label_col_s is not None else ""
            print(f"  Row {row_num}: type='{type_val}' | name='{name_val}' | label='{label_val}'")

# Remove the ones we already printed
extra_lists = referenced_lists - set(target_lists)
print(f"\nAdditional choice lists referenced in rows 660-720: {sorted(extra_lists)}")

# Print choices for additional lists
for tl in sorted(extra_lists):
    print(f"\n{'─' * 60}")
    print(f"List: {tl}")
    print(f"{'─' * 60}")
    if tl in all_choices:
        for name, label in all_choices[tl]:
            print(f"  {name:30s} | {label}")
    else:
        print(f"  *** NOT FOUND in choices sheet ***")

# --- SURVEY SHEET: rows 690-720 (kitchen garden section) ---
print("\n\n" + "=" * 80)
print("SURVEY SHEET - Rows 690-720 (Kitchen Garden Section)")
print("=" * 80)
print(f"{'Row':>4s} | {'Type':40s} | {'Name':30s} | Label")
print("-" * 140)

for row_num in range(690, 721):
    row = [survey_ws.cell(row=row_num, column=c+1).value for c in range(len(survey_headers))]
    type_val = row[type_col_s] if type_col_s is not None else ""
    name_val = row[name_col_s] if name_col_s is not None else ""
    label_val = row[label_col_s] if label_col_s is not None else ""

    type_str = str(type_val) if type_val else ""
    name_str = str(name_val) if name_val else ""
    label_str = str(label_val) if label_val else ""

    print(f"{row_num:4d} | {type_str:40s} | {name_str:30s} | {label_str}")

wb.close()
