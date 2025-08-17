import pandas as pd
import math as math

df = pd.read_csv('fischkonsum_umfrage.csv', delimiter=';', header=0).copy()

def removeEuroIfExists(var):
    if(isinstance(var, str) and var.endswith('€')):
        return var.replace('€', '')
    return var
    
def deleteNonNumberValue(var): 
    if(math.isnan(var)):
        return ''
    return var

df['Ausgaben_pro_Monat'] = df['Ausgaben_pro_Monat'].apply(removeEuroIfExists)
df['Ausgaben_pro_Monat'] = pd.to_numeric(df['Ausgaben_pro_Monat'], errors='coerce')

df.fillna({"Name": 'Keine Angabe', "Geschlecht": 'Keine Angabe'}, inplace=True)
df.dropna(subset=['Lieblingsfisch', 'Zubereitungsart', 'Ausgaben_pro_Monat'], inplace=True)



print(df.to_string()) 

