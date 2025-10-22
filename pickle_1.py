import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
# Archivos pickle: convierten un objeto de Python (en algo) para
# guardar e importar desde otro archivo de Python.
import pickle
df = pd.read_csv('penguins.csv')
#print(df.head())

# borrar filas con valores nulos
df.dropna(inplace=True)
# Valores de salida Output
y = df['species']
print('Variables de salida')
print(y.unique())
# Valores de entrada features
X = df[['bill_length_mm', 'bill_depth_mm','flipper_length_mm', 
                       'body_mass_g','island' , 'sex']]
# Codificación 
X = pd.get_dummies(X)
y, uniques = pd.factorize(y)

print('Variables de salida')
print(uniques)
print('Variables de entrada')
print(X.head())

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=.8)
# Modelo árboles aleatorios 
rfc = RandomForestClassifier(random_state=15)
rfc.fit(x_train, y_train)
y_pred = rfc.predict(x_test)
score = accuracy_score(y_pred, y_test)
print('Prescición del modelo: {}'.format(score))
rf_pickle = open('random_forest_penguin.pickle', 'wb')
pickle.dump(rfc, rf_pickle)
# open() crea dos archivos pickle
rf_pickle.close()
#  wb (write bytes): indica a Python que queremos escribir, no leer, en el archivo output_penguin.pickle
output_pickle = open('output_penguin.pickle', 'wb')
# pickle.dump() escribe los archivos de Python en output_penguin.pickle
pickle.dump(uniques, output_pickle)
# close()  cierra los archivos
output_pickle.close() # type: ignore