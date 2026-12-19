import json
import re
from pathlib import Path

import gradio as gr
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK stopwords when the app starts for the first time.
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))

FAQ_PATH = Path(__file__).parent / "faqs.json"
MATCH_THRESHOLD = 0.15


def preprocess(text):
    """Lowercase text, remove punctuation, and remove common stopwords."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    words = [word for word in words if word not in STOP_WORDS]
    return " ".join(words)


def load_faqs():
    with FAQ_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return data["faqs"]


faqs = load_faqs()
faq_questions = [faq["question"] for faq in faqs]
clean_questions = [preprocess(question) for question in faq_questions]

# Convert FAQ questions into TF-IDF vectors.
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(clean_questions)


def chatbot(user_question):
    if not user_question or not user_question.strip():
        return "Please enter a question."

    cleaned_question = preprocess(user_question)
    if not cleaned_question:
        return "Please ask a question using a few meaningful words."

    question_vector = vectorizer.transform([cleaned_question])
    similarity_scores = cosine_similarity(question_vector, faq_vectors)[0]

    best_index = similarity_scores.argmax()
    best_score = similarity_scores[best_index]

    if best_score < MATCH_THRESHOLD:
        return (
            "Sorry, I could not find a matching FAQ. "
            "Please try rephrasing your question."
        )

    return faqs[best_index]["answer"]


demo = gr.Interface(
    fn=chatbot,
    inputs=gr.Textbox(
        lines=2,
        label="Your question",
        placeholder="Example: How can I apply for admission?"
    ),
    outputs=gr.Textbox(label="Chatbot answer"),
    title="FAQ Chatbot",
    description=(
        "Ask a question about admissions, courses, fees, hostel, "
        "library, or examinations."
    ),
    examples=[
        ["How can I apply for admission?"],
        ["What courses are available?"],
        ["Is hostel accommodation available?"],
        ["What are the library timings?"]
    ],
)

if __name__ == "__main__":
    demo.launch()
