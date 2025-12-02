import pandas as pd

def load_csv(path):
    """Loads a CSV into a Pandas DataFrame.
      Prints basic info (# rows, columns). 
      Converts column names to lowercase."""
    
    # read_csv already handles file opening internally.
    #  If we wrap it in open(), we're adding pointless ceremony.

    dataf = pd.read_csv(path)
    row_count = dataf.shape[0]
    col_count = dataf.shape[1]

    dataf.columns = [col.lower() for col in dataf.columns]

    print(f"Rows: {row_count}, Columns: {col_count}")
    return dataf
    

def drop_bad_rows(dataf):
    """Remove rows that don’t match the modal row length.
       Report how many rows were dropped."""
    
    modal_length = dataf.count(axis=1).mode()[0]
    initial_row_count = dataf.shape[0]
    cleaned_dataf = dataf[dataf.count(axis=1) == modal_length]
    final_row_count = cleaned_dataf.shape[0]
    dropped_rows = initial_row_count - final_row_count
    print(f"Dropped {dropped_rows} rows that did not match modal length of {modal_length}.")
    return cleaned_dataf

def enforce_types(dataf, schema):
    """Convert columns to those types. 
    Coerce errors, filling them with NaN if conversion fails. 
    Return cleaned DataFrame."""

    # A schema is a dict of column names to types, e.g.:
    # schema = { 
    #     'age': 'Int64',
    #     'name': 'string',
    #     'height': 'float64'
    # }

    for col, dtype in schema.items():
        if col not in dataf.columns:
            print(f"Warning: Column {col} not found")
            continue

        if dtype in ["int64", "Int64", "float64"]:
            dataf[col] = pd.to_numeric(dataf[col], errors="coerce")
            if dtype == "Int64":
                dataf[col] = dataf[col].astype("Int64")

        elif dtype == "string":
            dataf[col] = dataf[col].astype("string")

        else:
            print(f"Warning: Unsupported dtype {dtype}. Skipping.")

    return dataf


def save_clean_csv(dataf, path):
    """Saves DataFrame to CSV at given path."""
    dataf.to_csv(path, index=False)
    print(f"Saved cleaned CSV to {path}")