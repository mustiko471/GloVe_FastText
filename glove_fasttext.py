# ==========================================
# IMPORT LIBRARY
# ==========================================
import streamlit as st
import re
import pandas as pd

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# FastText (gensim)
from gensim.models import FastText, KeyedVectors

# ==========================================
# DOWNLOAD NLTK
# ==========================================
nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

# ==========================================
# SESSION STATE
# ==========================================
if "model" not in st.session_state:
    st.session_state.model = None

if "model_type" not in st.session_state:
    st.session_state.model_type = None

if "documents" not in st.session_state:
    st.session_state.documents = None


# ==========================================
# FUNCTION: LOAD DATASET
# ==========================================
def load_dataset(uploaded_file):
    """
    Membaca dataset CSV
    Dataset harus memiliki kolom 'text'
    """
    df = pd.read_csv(uploaded_file)

    if 'text' not in df.columns:
        st.error("Dataset harus memiliki kolom 'text'")
        return None

    return df['text'].tolist()


# ==========================================
# FUNCTION: PREPROCESSING
# ==========================================
def preprocess_text(text):
    """
    Tahapan preprocessing:
    - lowercase
    - hapus simbol
    - tokenisasi
    - stopword removal
    """

    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = text.lower()

    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]

    return tokens


# ==========================================
# TRAIN FASTTEXT
# ==========================================
def train_fasttext(tokenized_docs):
    """
    Melatih model FastText dari dataset
    """
    model = FastText(
        sentences=tokenized_docs,
        vector_size=100,
        window=5,
        min_count=1,
        workers=4
    )
    return model


# ==========================================
# LOAD GLOVE (FILE .TXT)
# ==========================================
def load_glove(glove_file):
    """
    Load pretrained GloVe
    Format file: word value1 value2 ...
    """
    model = KeyedVectors.load_word2vec_format(glove_file, binary=False, no_header=True)
    return model


# ==========================================
# STREAMLIT UI
# ==========================================
st.title("Word Vector Representations (GloVe & FastText)")

# Upload dataset
uploaded_file = st.file_uploader("Upload Dataset CSV", type=["csv"])

if uploaded_file:
    documents = load_dataset(uploaded_file)

    if documents:
        st.session_state.documents = documents
        st.success(f"Dataset loaded: {len(documents)} dokumen")


# ==========================================
# PILIH MODEL
# ==========================================
model_choice = st.selectbox(
    "Pilih Model",
    ["FastText", "GloVe"]
)

# ==========================================
# FASTTEXT TRAIN
# ==========================================
if model_choice == "FastText" and st.session_state.documents:

    if st.button("Train FastText"):

        with st.spinner("Training FastText..."):

            tokenized_docs = [
                preprocess_text(doc)
                for doc in st.session_state.documents
            ]

            st.session_state.model = train_fasttext(tokenized_docs)
            st.session_state.model_type = "fasttext"

            st.success("FastText model berhasil dibuat!")


# ==========================================
# GLOVE LOAD
# ==========================================
if model_choice == "GloVe":

    glove_file = st.file_uploader("Upload File GloVe (.txt)")

    if glove_file and st.button("Load GloVe"):

        with st.spinner("Loading GloVe..."):

            st.session_state.model = load_glove(glove_file)
            st.session_state.model_type = "glove"

            st.success("GloVe model berhasil dimuat!")


# ==========================================
# TAMPILKAN HASIL
# ==========================================
if st.session_state.model:

    model = st.session_state.model

    st.subheader("Word Vector")

    word = st.text_input("Masukkan kata:", key="word_input")

    if word:
        word = word.lower()

        try:
            vector = model.wv[word] if st.session_state.model_type == "fasttext" else model[word]

            st.write(f"Vector untuk '{word}':")
            st.write(vector[:10])

        except:
            st.warning("Kata tidak ditemukan")

    # ======================================
    # SIMILAR WORD
    # ======================================
    st.subheader("Similar Words")

    word_sim = st.text_input("Cari kata mirip:", key="similar_input")

    if word_sim:
        word_sim = word_sim.lower()

        try:
            similar = model.wv.most_similar(word_sim) if st.session_state.model_type == "fasttext" else model.most_similar(word_sim)

            for w, score in similar:
                st.write(f"{w} ({score:.3f})")

        except:
            st.warning("Kata tidak ditemukan")