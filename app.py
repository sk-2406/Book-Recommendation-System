# app.py
import streamlit as st
from model_utils import BookRecommender

# --------------------------
# UI Setup
# --------------------------
st.set_page_config(page_title="📚 Book Recommender", layout="centered", page_icon="📖")

st.markdown("""
    <h1 style='text-align: center; color: #3b82f6;'>📚 Intelligent Book Recommendation System</h1>
    <p style='text-align: center; font-size: 16px;'>
        Discover books that match your taste — powered by NLP and sentence embeddings.
    </p>
""", unsafe_allow_html=True)

# --------------------------
# Load Model
# --------------------------
@st.cache_resource
def load_model():
    return BookRecommender("books.csv")

with st.spinner("Loading NLP model and dataset..."):
    recommender = load_model()

# --------------------------
# Input Section
# --------------------------
st.markdown("### ✍️ Enter a book summary or description:")
user_input = st.text_area(
    "Book Summary",
    placeholder="Example: A young wizard discovers his magical powers and battles a dark lord...",
    height=150
)

col1, col2 = st.columns([1, 3])
with col1:
    submit = st.button("🔍 Recommend")

# --------------------------
# Display Recommendations
# --------------------------
if submit:
    if not user_input.strip():
        st.warning("⚠️ Please enter a description first.")
    else:
        with st.spinner("Finding similar books..."):
            results = recommender.recommend(user_input, top_k=5)
        st.success("✅ Recommendations found!")

        for book in results:
            with st.container():
                st.markdown(f"### 📖 {book['title']}")
                st.markdown(f"**👤 Author:** {book['author']}")
                st.progress(book["similarity"])
                st.markdown(f"📝 *{book['summary']}*")
                st.markdown("---")

# --------------------------
# Footer
# --------------------------
st.markdown("""
    <hr>
    <p style='text-align: center; font-size: 14px; color: grey;'>
        Built with ❤️ using <b>Streamlit</b> & <b>Sentence Transformers</b>.
    </p>
""", unsafe_allow_html=True)
