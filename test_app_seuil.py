"""Vérifie que le message affiché à l'utilisateur respecte le seuil de
décision à 0,5 documenté dans le README (« à risque » au-dessus,
« faible risque » en dessous). C'est la seule chose que l'application
produit réellement ; aucun test existant ne la couvre (les autres
portent sur le cache du modèle et sur le schéma du formulaire), alors
qu'une inversion du sens de la comparaison (>= en >, par exemple)
afficherait le message inverse à chaque utilisateur sans qu'aucun
test ne le signale.
"""
import os
from unittest.mock import MagicMock, patch

import streamlit as st
from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(__file__), "app.py")


def _fake_load(proba_churn):
    fake_preprocess = MagicMock()
    fake_preprocess.transform.return_value = MagicMock(toarray=lambda: [[0.0] * 11])
    fake_model = MagicMock()
    fake_model.predict_proba.return_value = [[1 - proba_churn, proba_churn]]

    def load(path):
        return fake_preprocess if path.endswith("preprocess.joblib") else fake_model

    return load


def _run_with_proba(proba_churn):
    st.cache_resource.clear()  # app.py met le modèle en cache : sans ça, le faux modèle du test précédent resterait
    with patch("joblib.load", side_effect=_fake_load(proba_churn)):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)
        at.button[0].click().run(timeout=15)
    assert not at.exception
    return at


def test_proba_sous_le_seuil_affiche_faible_risque():
    at = _run_with_proba(0.49)
    assert len(at.success) == 1
    assert len(at.error) == 0


def test_proba_au_seuil_affiche_a_risque():
    at = _run_with_proba(0.5)
    assert len(at.error) == 1
    assert len(at.success) == 0


def test_proba_au_dessus_du_seuil_affiche_a_risque():
    at = _run_with_proba(0.51)
    assert len(at.error) == 1
    assert len(at.success) == 0


if __name__ == "__main__":
    test_proba_sous_le_seuil_affiche_faible_risque()
    test_proba_au_seuil_affiche_a_risque()
    test_proba_au_dessus_du_seuil_affiche_a_risque()
    print("OK : le message de risque respecte le seuil 0,5 documenté dans le README.")
