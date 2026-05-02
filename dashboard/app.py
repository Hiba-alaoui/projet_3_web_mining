import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONFIGURATION DE LA PAGE
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Analyse d'Opinion et de Thématiques | Projet Web Mining",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# DESIGN CORPORATE (Style BI Sobres)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp {
        background-color: #F8FAFC;
        font-family: 'Inter', sans-serif;
    }

    h1, h2, h3 {
        color: #0F172A;
        font-weight: 700;
        letter-spacing: -0.02em;
    }

    /* Cartes BI / Corporate */
    [data-testid="stMetric"], .status-box {
        background: #FFFFFF !important;
        border-radius: 8px !important;
        padding: 1.25rem !important;
        border: 1px solid #E2E8F0 !important;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05) !important;
    }

    [data-testid="stMetricLabel"] {
        color: #64748B !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.025em;
    }

    [data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }

    /* Onglets épurés */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: transparent;
        border-bottom: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border: none;
        color: #64748B;
        font-weight: 500;
        font-size: 0.95rem;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        color: #2563EB !important;
        border-bottom: 2px solid #2563EB !important;
        background-color: transparent !important;
    }

    /* Boîtes de synthèse */
    .status-box {
        margin-bottom: 0.75rem;
        border-left: 4px solid #E2E8F0 !important;
    }
    .status-box strong {
        color: #0F172A;
        font-size: 1rem;
        display: block;
        margin-bottom: 0.25rem;
    }
    .status-box span {
        color: #475569;
        font-size: 0.85rem;
    }
    .status-box.critical { border-left-color: #EF4444 !important; }
    .status-box.success  { border-left-color: #10B981 !important; }

    /* Barre latérale */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    
    .sidebar-label {
        color: #94A3B8;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin: 1.25rem 0 0.5rem 0;
        font-weight: 700;
    }

    /* Masquage des éléments Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# CHARGEMENT DES DONNÉES
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    filepath = 'data/processed/reviews_fr_labeled.csv'
    return pd.read_csv(filepath) if os.path.exists(filepath) else pd.DataFrame()

@st.cache_data
def load_heatmap_data():
    path = 'outputs/topics/donnees_heatmap_theme_note.csv'
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_theme_notes():
    path = 'outputs/topics/theme_note_moyenne.csv'
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_shap_importance():
    path = 'outputs/shap/shap_global_importance.json'
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

@st.cache_data
def load_sentiment_metrics():
    path = 'outputs/sentiment_comparison.json'
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

# ---------------------------------------------------------------------------
# UTILITAIRES
# ---------------------------------------------------------------------------
def format_topic_name(raw_name):
    if not isinstance(raw_name, str):
        return str(raw_name)
    parts = raw_name.split('_')
    words = [p.capitalize() for p in parts if p.isalpha() and len(p) > 2]
    return " - ".join(words[:3]) if words else raw_name

# ---------------------------------------------------------------------------
# INITIALISATION
# ---------------------------------------------------------------------------
df = load_data()
theme_notes = load_theme_notes()
sentiment_results = load_sentiment_metrics()

if df.empty:
    st.error("Erreur : Données introuvables dans data/processed/.")
    st.stop()

# ---------------------------------------------------------------------------
# BARRE LATÉRALE (FILTRES)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<p class="sidebar-label">Filtres de segmentation</p>', unsafe_allow_html=True)
    sent_filter = st.multiselect(
        "Polarité des avis",
        options=["positif", "neutre", "négatif"],
        default=["positif", "neutre", "négatif"]
    )

    stars_range = st.slider(
        "Note (1 à 5 étoiles)",
        min_value=1, max_value=5,
        value=(1, 5)
    )

    st.markdown('<p class="sidebar-label">Recherche textuelle</p>', unsafe_allow_html=True)
    query = st.text_input("Rechercher un mot-clé", "")

# ---------------------------------------------------------------------------
# LOGIQUE DE FILTRAGE
# ---------------------------------------------------------------------------
df_filtered = df.copy()
if sent_filter:
    df_filtered = df_filtered[df_filtered['sentiment'].isin(sent_filter)]
df_filtered = df_filtered[(df_filtered['stars'] >= stars_range[0]) & (df_filtered['stars'] <= stars_range[1])]

df_search = df_filtered.copy()
if query:
    df_search = df_search[df_search['text'].str.contains(query, case=False, na=False)]

# ---------------------------------------------------------------------------
# ENTÊTE PRINCIPALE
# ---------------------------------------------------------------------------
st.title("Analyse d'Opinion et de Thématiques")
st.markdown("Plateforme d'analyse des avis clients — 208 160 verbatims")
st.markdown("---")

# ---------------------------------------------------------------------------
# INDICATEURS CLÉS (KPIs)
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Volume sélectionné", f"{len(df_filtered):,}")
with k2:
    val = df_filtered['stars'].mean() if not df_filtered.empty else 0
    st.metric("Note moyenne", f"{val:.2f} / 5")
with k3:
    if sentiment_results:
        # Affichage de la Baseline (TF-IDF)
        acc_base = sentiment_results.get('baseline', {}).get('metrics', {}).get('accuracy', 0)
        st.metric("Fiabilité (Baseline)", f"{acc_base * 100:.1f} %")
with k4:
    if sentiment_results:
        # Affichage du Plan B (Sentence-BERT) - Modèle de production
        acc_adv = sentiment_results.get('plan_b', {}).get('metrics', {}).get('accuracy', 0)
        st.metric("Fiabilité (S-BERT)", f"{acc_adv * 100:.1f} %")

# ---------------------------------------------------------------------------
# NAVIGATION PAR ONGLETS
# ---------------------------------------------------------------------------
tab_overview, tab_aspects, tab_search, tab_shap, tab_insights = st.tabs([
    "Vue d'ensemble",
    "Analyse des aspects",
    "Recherche textuelle",
    "Explicabilité du modèle",
    "Synthèse des résultats"
])

# --- ONGLET 1 : VUE D'ENSEMBLE ---
with tab_overview:
    if df_filtered.empty:
        st.info("Aucun avis ne correspond aux filtres actuels.")
    else:
        c1, c2 = st.columns([3, 2])
        with c1:
            fig = px.histogram(
                df_filtered, x='stars', color='sentiment',
                title="Distribution des notes par polarité",
                category_orders={"stars": [1, 2, 3, 4, 5]},
                color_discrete_map={"négatif": "#EF4444", "neutre": "#94A3B8", "positif": "#10B981"},
                labels={"stars": "Note", "count": "Nombre d'avis"},
                barmode="stack"
            )
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("**Principaux termes identifiés**")
            text_wc = " ".join(df_filtered['text_clean'].dropna().sample(min(5000, len(df_filtered)), random_state=42).astype(str))
            if text_wc.strip():
                wc = WordCloud(width=600, height=450, background_color='white', colormap='Blues', max_words=80).generate(text_wc)
                fig_wc, ax = plt.subplots(figsize=(6, 4.5))
                ax.imshow(wc, interpolation='bilinear')
                ax.axis("off")
                plt.tight_layout(pad=0)
                st.pyplot(fig_wc)
                plt.close()

# --- ONGLET 2 : ANALYSE DES ASPECTS ---
with tab_aspects:
    st.markdown("Impact des thématiques extraites par BERTopic sur la satisfaction client.")
    hm_df = load_heatmap_data()
    if hm_df is not None:
        star_cols = [c for c in hm_df.columns if c.isdigit()]
        hm_vis = hm_df.sort_values(by='Topic').head(15).copy()
        hm_vis['Aspect'] = hm_vis['Name'].apply(format_topic_name)
        
        fig_hm = go.Figure(data=go.Heatmap(
            z=hm_vis[star_cols].values,
            x=[f"{c} Étoile{'s' if int(c)>1 else ''}" for c in star_cols],
            y=hm_vis['Aspect'],
            colorscale='Blues'
        ))
        fig_hm.update_layout(title="Heatmap : Thème vs Note", height=500, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_hm, use_container_width=True)
        st.caption("Information : Les aspects sont identifiés de manière automatisée par clustering sémantique.")
    else:
        st.warning("Fichier de données thématiques introuvable.")

# --- ONGLET 3 : RECHERCHE TEXTUELLE ---
with tab_search:
    st.markdown("Exploration des verbatims par recherche de motifs dans le texte.")
    if query:
        st.markdown(f"Résultats pour : **{query}**")
        st.dataframe(df_search[['stars', 'sentiment', 'text']].head(100), use_container_width=True)
    else:
        st.info("Utilisez le champ 'Rechercher un mot-clé' dans la barre latérale.")

# --- ONGLET 4 : EXPLICABILITÉ DU MODÈLE ---
with tab_shap:
    st.markdown("Analyse des termes influençant la classification automatique des sentiments (Signaux SHAP).")
    shap_json = load_shap_importance()
    if shap_json:
        sent_choice = st.selectbox("Classe de sentiment :", options=["positif", "négatif", "neutre"])
        data_s = pd.DataFrame(shap_json.get(sent_choice, [])).sort_values(by='importance').tail(15)
        fig_s = px.bar(data_s, x='importance', y='feature', orientation='h', title=f"Termes influents : {sent_choice}", color_discrete_sequence=["#2563EB"])
        fig_s.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_s, use_container_width=True)
    else:
        st.warning("Données d'explicabilité SHAP introuvables.")

# --- ONGLET 5 : SYNTHÈSE DES RÉSULTATS ---
with tab_insights:
    if theme_notes is not None and not theme_notes.empty:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Points de friction détectés")
            for _, row in theme_notes.sort_values(by='note_moyenne').head(3).iterrows():
                st.markdown(f'<div class="status-box critical"><strong>{format_topic_name(row["Name"])}</strong><span>Note moyenne : {row["note_moyenne"]:.2f}/5</span></div>', unsafe_allow_html=True)
        with col2:
            st.subheader("Leviers de satisfaction")
            for _, row in theme_notes.sort_values(by='note_moyenne', ascending=False).head(3).iterrows():
                st.markdown(f'<div class="status-box success"><strong>{format_topic_name(row["Name"])}</strong><span>Note moyenne : {row["note_moyenne"]:.2f}/5</span></div>', unsafe_allow_html=True)
    else:
        st.info("Les données thématiques ne sont pas chargées.")

st.markdown("---")
st.caption("Dashboard Analytique | Projet Web Mining | 2026")
----------------------------
st.markdown("---")
st.caption("Dashboard Analytique | Avis E-commerce | 2026")
