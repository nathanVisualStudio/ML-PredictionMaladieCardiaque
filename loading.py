import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#Methode pour charger le csv ( attention au chemin ).
def load_donner():
    return pd.read_csv("heart.csv")

heart = load_donner()

#séparation de x et y.
X = heart.drop(columns=['target'])
y = heart['target']

#normalisation des données.
scaler = StandardScaler() #On crée l'objet pour pouvoir ensuite utiliser ca fonction de fit avec X en param.
X_scaled = scaler.fit_transform(X)

#Séparation ( toujours avec le X normaliser et le y normal)
X_train, X_test, y_train, y_test = train_test_split(X_scaled , y , random_state=42, test_size=0.2)
model = LogisticRegression()

model.fit(X_train, y_train)



plt.scatter(heart['age'], heart['chol'], alpha=0.6, color='purple')

plt.title("Relation age - cholesterol")
plt.xlabel("Âge")
plt.ylabel("Cholestérol")
plt.show()

