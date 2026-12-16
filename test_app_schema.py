"""Vérifie que les champs du formulaire (app.py) correspondent aux colonnes
utilisées pour l'entraînement (Churn_Modelling.csv). Une clé mal orthographiée
dans app.py romprait toute prédiction sans que rien ne le signale avant
qu'un utilisateur clique sur le bouton.
"""
import ast
import csv
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _form_fields():
    with open(os.path.join(BASE_DIR, "app.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "DataFrame"
            and node.args
            and isinstance(node.args[0], ast.List)
            and node.args[0].elts
            and isinstance(node.args[0].elts[0], ast.Dict)
        ):
            return {k.value for k in node.args[0].elts[0].keys}
    raise AssertionError("pd.DataFrame([{...}]) introuvable dans app.py")


def _training_columns():
    with open(os.path.join(BASE_DIR, "Churn_Modelling.csv"), encoding="utf-8") as f:
        header = next(csv.reader(f))
    excluded = {"RowNumber", "CustomerId", "Surname", "Exited"}
    return {c for c in header if c not in excluded}


def test_form_matches_training_columns():
    form_fields = _form_fields()
    training_columns = _training_columns()
    assert form_fields == training_columns, (
        f"app.py envoie {form_fields} mais l'entraînement attend {training_columns}"
    )


if __name__ == "__main__":
    test_form_matches_training_columns()
    print("OK : les champs du formulaire app.py correspondent aux colonnes d'entraînement.")
