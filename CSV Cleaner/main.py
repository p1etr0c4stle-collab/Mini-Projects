import pandas as pd

f = input("Enter file name: ")
# We assume extra spaces, bad headers, mixed data types and some messy stuff is included in the file.

with open(f, 'r', encoding='utf-8', errors='ignore') as file:
    head = [next(file) for _ in range(3)]
    print("Preview of file:")
    for line in head:
        print(line.strip())
    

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

# cleaning columns
df.columns = df.columns.str.strip()
numeric_keywords = ["price", "cost", "amount", "total", "number", "count",
                     "quantity", "stock", "age", "id"]
date_keywords = ["date", "time", "year", "month", "day"]
for col in df.columns:
    if any(keyword in col.lower() for keyword in numeric_keywords):
        df[col] = pd.to_numeric(df[col], errors='coerce')
    elif any(keyword in col.lower() for keyword in date_keywords):
        df[col] = pd.to_datetime(df[col], errors='coerce')
    else:
        df[col] = df[col].astype(str).str.strip()
        df[col].replace({'': "Unknown"}, inplace=True)

print(df.dtypes)

df.dropna(how='all', inplace=True)

df = df.loc[:, ~df.columns.duplicated()]
df.drop_duplicates(inplace=True)

print(df.describe())

df.to_csv("cleaned_data.csv", index=False, encoding="utf-8")
print("Cleaned data saved to 'cleaned_data.csv'")