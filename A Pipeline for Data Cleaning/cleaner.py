# cleans the data only. Meaning:
# missing file CHECK
# wrong delimiter
# encoding issues CHECK
# column names with weird characters
# rows with inconsistent length CHECK
import csv
from collections import Counter
import pandas as pd

def load_csv(f):
    try:
        with open(f, 'r', encoding='utf-8', errors='ignore') as file:
            head = [next(file) for _ in range(3)]
            preview = "\n".join([line.strip() for line in head])
            return f"Preview of file:\n{preview}"

    except FileNotFoundError:
        return "Error. Missing File."
    
def encoding_fixer(f):
# fixing encoding issues
    try:
        df = pd.read_csv(
            f,
            sep=r'\s*,\s*',
            engine='python',
            skipinitialspace=True,
            encoding='utf-8',
            on_bad_lines='skip'
        )
    except UnicodeDecodeError:
        df = pd.read_csv(
            f,
            sep=r'\s*,\s*',
            engine='python',
            skipinitialspace=True,
            encoding='windows-1252',
            on_bad_lines='skip'
        )
    return df

def row_consistency(file_obj):
    # Rows with length == mode → keep
    # Rows with length < mode → pad
    # Rows with length > mode → drop or log
    all_rows = []
    with open(file_obj, 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f)
        for row in reader:
            all_rows.append(row)

    row_lengths = [len(r) for r in all_rows]
    length_counts = Counter(row_lengths)
    mode_length = length_counts.most_common(1)[0][0]

    clean_rows = []
    dropped_rows = 0

    for row in all_rows:
        if len(row) == mode_length:
            clean_rows.append(row)

        elif len(row) < mode_length:
            needed = mode_length - len(row)
            padded = row + [''] * needed
            clean_rows.append(padded)

        elif len(row) > mode_length:
            dropped_rows += 1
            continue

    print(f"[INFO] Mode row length: {mode_length}")
    print(f"[INFO] Total rows dropped: {dropped_rows}")

    return clean_rows

def data_type_manager(df):
    true_values = {"yes", "y", "true", "t", "1"}
    false_values = {"no", "n", "false", "f", "0"}

    for col in df.columns:

        # Skip already-categorical to avoid unnecessary work
        col_series = df[col]

        # ---------- TRY NUMERIC ----------
        converted_num = pd.to_numeric(col_series, errors='coerce')
        numeric_ratio = converted_num.notna().mean()

        if numeric_ratio == 1.0:
            # All numeric → choose int or float
            if (converted_num.dropna() % 1 == 0).all():
                df[col] = converted_num.astype('Int64')  # nullable int
            else:
                df[col] = converted_num.astype(float)
            continue

        # ---------- TRY BOOLEAN ----------
        lowered = col_series.astype(str).str.lower()

        unique_vals = set(lowered.unique())

        if unique_vals.issubset(true_values.union(false_values)):
            df[col] = lowered.isin(true_values)
            continue

        # ---------- TRY DATE ----------
        converted_date = pd.to_datetime(col_series, errors='coerce')
        if converted_date.notna().sum() >= len(df) * 0.80:  # mostly dates
            df[col] = converted_date
            continue

        # ---------- FALLBACK: CATEGORY ----------
        df[col] = df[col].astype('category')

    return df


def column_cleansing(f):
    # Accept either a filepath or a DataFrame
    if isinstance(f, pd.DataFrame):
        df = f.copy()
    else:
        df = encoding_fixer(f)

    # ---- CLEAN COLUMN NAMES ----
    # lowercase → strip spaces → replace spaces with '_' → remove illegal chars
    illegal_char_pattern = r'[/\?.,!@#$%^&*(){}[\]<>:;\\|"]'
    df.columns = (
        df.columns
        .str.lower()
        .str.strip()
        .str.replace(' ', '_')
        .str.replace(illegal_char_pattern, '', regex=True)
    )

    NUMERIC_THRESHOLD = 0.60
    non_negative_keywords = [
        "age", "quantity", "count", "number", "items", "employees",
        "dependents", "views", "downloads", "duration", "distance",
        "total", "amount", "price"
    ]

    for col in df.columns:
        converted = pd.to_numeric(df[col], errors='coerce')
        numeric_ratio = converted.notna().mean()

        if numeric_ratio >= NUMERIC_THRESHOLD:
            # This column is numeric
            df[col] = converted
            col_mean = df[col].mean()
            df[col].fillna(col_mean, inplace=True)

            if any(keyword in col for keyword in non_negative_keywords):
                df[col] = df[col].abs()

        else:
            # Only string/object columns get string ops
            if df[col].dtype == 'object':
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.lower()
                    .str.strip()
                    .str.replace(illegal_char_pattern, '', regex=True)
                )

    return df
def _cli():
    input_file = input("Enter file name: ")
    clean_rows = row_consistency(input_file)
    df = pd.DataFrame(clean_rows)
    df = column_cleansing(df)
    df = data_type_manager(df)
    df.to_csv("cleaned_data.csv", index=False)
    print("Cleaned data saved.")


if __name__ == "__main__":
    _cli()