# Prédiction du départ des clients (churn)

Un réseau de neurones estime la probabilité qu'un client bancaire résilie, et une application Streamlit présente le résultat.

![Formulaire de l'application](docs/formulaire.png)
![Résultat de la prédiction](docs/resultat.png)

## Ce que fait le projet

- Analyse un jeu de 10 000 clients (`Churn_Modelling`) : taux de départ par pays, genre, activité et nombre de produits, comparaison des variables numériques, corrélations.
- Prépare les données : suppression des identifiants, standardisation des variables numériques, encodage des variables catégorielles (pays, genre), séparation 80 % / 20 % stratifiée.
- Entraîne un réseau de neurones (perceptron multicouche, 2 couches cachées de 32 et 16 neurones). Sur le jeu de test (2 000 clients, seuil 0,5) : exactitude 0,86 et ROC-AUC 0,84.
- Compare plusieurs seuils de décision (0,3 à 0,6) : à 0,3, le rappel sur les clients perdus monte à 0,61 (contre 0,48 à 0,5), au prix d'une précision plus faible.
- Sauvegarde le prétraitement et le modèle (`.joblib`) et les sert dans une application Streamlit : l'utilisateur saisit le profil d'un client et obtient la probabilité de départ, avec un message « client à risque » ou « client à faible risque ».

## Outils

Python, pandas, NumPy, scikit-learn (`ColumnTransformer`, `MLPClassifier`), Matplotlib, joblib, Streamlit, Jupyter. Le notebook prévoit aussi une variante Keras/TensorFlow, non utilisée lors de l'entraînement présenté.

## Lancer le projet

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pour refaire l'analyse et l'entraînement : `pip install -r requirements-notebook.txt` (ajoute Matplotlib et TensorFlow), puis ouvrir `Projet_Churn_ANN.ipynb`.

## Structure

```
├── app.py                      # application Streamlit
├── Projet_Churn_ANN.ipynb      # analyse, entraînement, évaluation
├── Churn_Modelling.csv         # données
├── preprocess.joblib           # prétraitement sauvegardé
├── mlp_model.joblib            # modèle sauvegardé
├── requirements.txt            # application
├── requirements-notebook.txt   # notebook : Matplotlib, TensorFlow
├── deep-learning-project.pdf      # énoncé du devoir
└── docs/                       # captures d'écran
```

Projet de Mario-Giovani ADUAYI-AKUE (Phlorisse) — [GitHub](https://github.com/magi22) · [LinkedIn](https://www.linkedin.com/in/phlorisse)

<details><summary>English</summary>

**Customer churn prediction.** A neural network (scikit-learn MLP, 32-16 hidden units) estimates the probability that a bank customer leaves, trained on the 10,000-row Churn_Modelling dataset after exploratory analysis and preprocessing (scaling, one-hot encoding, stratified 80/20 split). On the test set (threshold 0.5): accuracy 0.86, ROC-AUC 0.84. A Streamlit app takes a customer profile and returns the churn probability with a risk message.

Run: `pip install -r requirements.txt` then `streamlit run app.py`. For the notebook: `pip install -r requirements-notebook.txt`.

</details>
