import pandas as pd
from sklearn.model_selection import train_test_split

# Pfad zur originalen HAM10000-Metadaten-Datei
INPUT_CSV = r"C:\Users\Asus\Documents\Uni\Seminar\data\test\HAM10000_metadata.csv"
#INPUT_CSV = "HAM10000_metadata.csv"
OUTPUT_CSV = r"C:\Users\Asus\Documents\Uni\Seminar\data\test\HAM10000_metadata_out.csv"
#OUTPUT_CSV = "HAM10000_binary.csv"

# Maligne Klassen laut Literatur
MALIGNANT = {"mel", "bcc", "akiec"}

df = pd.read_csv(INPUT_CSV)

# Binäres Label erzeugen
df["target"] = df["dx"].apply(lambda x: 1 if x in MALIGNANT else 0)

# Optionale Altersgruppen (für Purity)
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 30, 50, 70, 120],
    labels=["young", "mid", "old", "very_old"]
)

# Optional: nur relevante Spalten behalten
df = df[
    ["image_id", "target", "sex", "age_group", "localization"]
]

df.to_csv(OUTPUT_CSV, index=False)

print(f"Saved processed CSV to {OUTPUT_CSV}")

df = pd.read_csv(OUTPUT_CSV)

train_df, temp_df = train_test_split(
    df, test_size=0.3, stratify=df["target"], random_state=42
)

val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df["target"], random_state=42
)

train_df.to_csv(r"C:\Users\Asus\Documents\Uni\Seminar\data\test\HAM10000_train.csv", index=False)
val_df.to_csv(r"C:\Users\Asus\Documents\Uni\Seminar\data\test\HAM10000_val.csv", index=False)
test_df.to_csv(r"C:\Users\Asus\Documents\Uni\Seminar\data\test\HAM10000_test.csv", index=False)

