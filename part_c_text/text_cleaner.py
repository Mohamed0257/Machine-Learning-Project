import re
import nltk
from nltk.corpus import stopwords


try:
    raw_arabic_stopwords = set(stopwords.words("arabic"))
    english_stopwords = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    raw_arabic_stopwords = set(stopwords.words("arabic"))
    english_stopwords = set(stopwords.words("english"))


def normalize_arabic_letters(text):
    
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)

    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    return text



arabic_stopwords = set()
for word in raw_arabic_stopwords:
    arabic_stopwords.add(normalize_arabic_letters(word))


all_stopwords = arabic_stopwords.union(english_stopwords)


def clean_text(text):
    
    if not isinstance(text, str):
        return ""

    text = text.lower()

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"\d+", " ", text)

    text = normalize_arabic_letters(text)

    text = re.sub(r"[^\u0621-\u064Aa-z\s]", " ", text)

    words = text.split()
    clean_words = []
    for word in words:
        if word not in all_stopwords and len(word) > 1:
            clean_words.append(word)

    return " ".join(clean_words)

# testing the cleaner's functionality
if __name__ == "__main__":
    sample = "<p>أعلنَ البنكُ المركزي في مصر 2026 عن Tech news! https://example.com</p>"
    print("RAW:    ", sample)
    print("CLEANED:", clean_text(sample))