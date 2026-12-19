# FAQ Chatbot

A beginner-friendly FAQ chatbot built with Python.

## Features

- Stores frequently asked questions and answers in `faqs.json`.
- Preprocesses text using NLTK.
- Converts questions into TF-IDF vectors.
- Uses cosine similarity to find the closest FAQ question.
- Displays the matching answer in a Gradio interface.

## Project files

- `app.py` — chatbot program and interface.
- `faqs.json` — sample questions and answers.
- `requirements.txt` — required Python packages.
- `.gitignore` — files Git should ignore.

## Run the chatbot

GitHub is used to store the project files. It does not run this Python chatbot by itself.

In a Python environment with internet access, run:

```bash
pip install -r requirements.txt
python app.py
```

Open the Gradio URL printed in the terminal.

## Edit the FAQs

Open `faqs.json` and add question-and-answer objects inside the `faqs` list. Keep the JSON format valid.

## How it works

1. NLTK preprocessing lowercases text, removes punctuation, and removes common stopwords.
2. TF-IDF converts FAQ questions into numerical vectors.
3. Cosine similarity compares the user's question with the stored questions.
4. The chatbot returns the answer for the closest match if its score passes the threshold.

## Important

The FAQ content is sample content. Replace it with accurate information for the topic you choose.
