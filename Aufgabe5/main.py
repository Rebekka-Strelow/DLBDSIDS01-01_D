from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

# CSV mit Bewertungen laden
df = pd.read_csv("pinguin_kundendaten_clustered_bewertung.csv", sep=";").copy()

# Zielvariable: Zufrieden (1 = Bewertung >= 4, sonst 0)
df["Zufrieden"] = (df["Kundenbewertung"] >= 4).astype(int)

# One-Hot-Encoding für Lieblingsfisch
df_encoded = pd.get_dummies(df, columns=["Lieblingsfisch"], drop_first=True)

# Features & Ziel
X = df_encoded.drop(columns=["Pinguin_ID", "Kundenbewertung", "Zufrieden"])
y = df_encoded["Zufrieden"]

# Train-Test-Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Logistische Regression trainieren
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Vorhersagen
y_pred = model.predict(X_test)

# Auswertung
report = classification_report(y_test, y_pred)
matrix = confusion_matrix(y_test, y_pred)

# Ergebnisse der logistischen Regression anzeigen
print("Klassifikationsbericht:\n", classification_report(y_test, y_pred))
print("Konfusionsmatrix:\n", confusion_matrix(y_test, y_pred))

# Einflussfaktoren sortiert ausgeben
coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Koeffizient": model.coef_[0]
}).sort_values(by="Koeffizient", ascending=False)

print("\nEinfluss der Features auf die Zufriedenheit:")
print(coef_df)