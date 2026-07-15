import pandas as pd

df = pd.read_csv("catalog.csv")

df["text_for_embedding"] = (
    df["name"] + ". " + df["description"]
)

# Normalización: que precios altos no dominen el embedding
df["price_norm"] = (df["price"] - df["price"].min()) / (
    df["price"].max() - df["price"].min()
)