"""Vérifie que le modèle et le prétraitement ne sont chargés qu'une seule fois,
même après plusieurs interactions (reruns Streamlit) : sans @st.cache_resource,
app.py rappelait joblib.load() à chaque clic/slider."""
import os
from unittest.mock import MagicMock, patch

import streamlit as st
from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(__file__), "app.py")


def test_artifacts_loaded_once_across_reruns():
    st.cache_resource.clear()  # repartir d'un cache vide, quel que soit l'ordre des tests
    fake_preprocess = MagicMock()
    fake_preprocess.transform.return_value = MagicMock(toarray=lambda: [[0.0] * 11])
    fake_model = MagicMock()
    fake_model.predict_proba.return_value = [[0.7, 0.3]]

    # Un seul appel attendu par fichier : un 3e appel lève StopIteration.
    with patch("joblib.load", side_effect=[fake_preprocess, fake_model]) as mock_load:
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)
        at.slider[0].set_value(55).run(timeout=15)  # simule une 2e interaction utilisateur
        assert mock_load.call_count == 2
        assert not at.exception


if __name__ == "__main__":
    test_artifacts_loaded_once_across_reruns()
    print("OK : chargement unique confirmé sur 2 reruns")
