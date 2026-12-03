"""Page de test Streamlit de la recherche MaintiDoc (livrable 2).

    streamlit run interface/app.py

La page n'accède à aucune donnée directement : elle appelle l'API (MAINTIDOC_API, défaut http://localhost:8000),
qui applique le contrôle d'accès. L'utilisateur fictif est choisi dans la barre latérale.
"""
from __future__ import annotations

import os

import requests
import streamlit as st

API = os.environ.get("MAINTIDOC_API", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="MaintiDoc · recherche", page_icon="🔧", layout="wide")


@st.cache_data(ttl=60)
def utilisateurs():
    return requests.get(f"{API}/utilisateurs", timeout=10).json()


def entete(uid):
    return {"X-Utilisateur": uid}


try:
    liste = utilisateurs()
except requests.RequestException:
    st.error(f"API injoignable : {API}. Lancer d'abord : uvicorn src.api.main:app --port 8000")
    st.stop()

ids = [u["id"] for u in liste]
demande = st.query_params.get("utilisateur")          # ex. ?utilisateur=tech_dashboard (démonstration, captures)
with st.sidebar:
    st.header("Utilisateur fictif")
    choix = st.selectbox("Identité", ids, index=ids.index(demande) if demande in ids else 2,
                         format_func=lambda i: next(f"{u['id']} — {u['nom']}" for u in liste if u["id"] == i))
    st.caption("Groupes : " + ", ".join(next(u["groupes"] for u in liste if u["id"] == choix)))
    configuration = st.radio("Configuration", ["texte_image", "texte"],
                             format_func=lambda c: {"texte_image": "texte + images (RRF)", "texte": "texte seul"}[c])
    st.divider()
    st.subheader("Ouvrir une page")
    st.caption("Le contrôle d'accès s'applique aussi à l'ouverture directe d'un document.")
    doc_direct = st.text_input("document_id", value="note_couts_diesel")
    page_direct = st.number_input("page", min_value=1, value=1)
    ouvrir_direct = st.button("Ouvrir")

st.title("MaintiDoc — recherche multimodale")
st.caption("Livrable 2 : les 5 éléments les plus pertinents parmi les documents autorisés pour l'utilisateur. "
           "La réponse rédigée par le modèle vision-langage arrive en semaine 3.")

if ouvrir_direct:
    r = requests.get(f"{API}/pages/{doc_direct}/{int(page_direct)}", headers=entete(choix), timeout=30)
    if r.status_code == 200:
        st.success(f"Accès autorisé : {doc_direct}, page {int(page_direct)}")
        st.image(r.content, width=520)
    else:
        st.error(f"Accès refusé (HTTP {r.status_code}) : {r.json().get('detail')}")

with st.form("recherche"):
    question = st.text_input("Question", placeholder="Ex. : Que signifie le code P0420 et que faut-il vérifier ?")
    photo = st.file_uploader("Photo (facultative)", type=["jpg", "jpeg", "png"])
    envoyer = st.form_submit_button("Rechercher", type="primary")

if envoyer:
    fichiers = {"photo": (photo.name, photo.getvalue(), photo.type)} if photo else None
    r = requests.post(f"{API}/search", headers=entete(choix), timeout=120,
                      data={"question": question, "configuration": configuration, "top_k": 5}, files=fichiers)
    if r.status_code != 200:
        st.error(f"Erreur {r.status_code} : {r.json().get('detail')}")
        st.stop()
    # Résultats gardés pour la session : ils restent affichés si l'on ouvre ensuite une page dans la barre latérale.
    st.session_state["derniere"] = {"rep": r.json(), "photo": photo.getvalue() if photo else None, "utilisateur": choix}

derniere = st.session_state.get("derniere")
if derniere and derniere["utilisateur"] != choix:
    derniere = st.session_state["derniere"] = None          # changement d'utilisateur : on n'affiche plus rien
if derniere:
    rep = derniere["rep"]
    if derniere["photo"]:
        st.image(derniere["photo"], caption="Photo jointe", width=360)
    st.subheader(f"{len(rep['resultats'])} résultats pour {rep['utilisateur']} ({', '.join(rep['groupes'])})")
    if not rep["resultats"]:
        st.warning("Aucun élément autorisé ne correspond à la question.")
    for x in rep["resultats"]:
        with st.container(border=True):
            gauche, droite = st.columns([1, 3]) if x["url_miniature"] else (None, st.container())
            if gauche is not None:
                img = requests.get(API + x["url_miniature"], headers=entete(choix), timeout=30)
                if img.status_code == 200:
                    gauche.image(img.content, use_container_width=True)
            droite.markdown(f"**{x['rang']}. {x['document_id']}** · page {x['page']} · {x['element_type']} "
                            f"`{x['element_id']}` · score RRF {x['score']:.4f}")
            droite.caption(f"{x['titre_document']} — {x['version']}" + (f" · {x['section']}" if x["section"] else "")
                           + (" · texte lu par OCR" if x["source_ocr"] else ""))
            if x["extrait"] and x["element_type"] == "tableau":
                droite.markdown(x["extrait"].replace(" […]", ""))       # tableau Markdown rendu comme un tableau
            elif x["extrait"]:
                droite.text(x["extrait"][:600])
            droite.caption("trouvé par : " + ", ".join(f"{k} n°{v}" for k, v in x["listes"].items()))
