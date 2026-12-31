
import string
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK resources
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

# Load English stopwords
# Load English stopwords
stop_words = set(stopwords.words("english"))

# Preserve important negation words
negation_words = {
    "no", "nor", "not",
    "dont", "doesnt", "didnt",
    "isnt", "wasnt", "werent",
    "wont", "wouldnt", "couldnt",
    "shouldnt", "cant", "cannot",
    "never"
}

stop_words = stop_words - negation_words


def preprocess_text(text):

    # 1. Convert text to lowercase
    text = text.lower()

    # 2. Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # 3. Remove numbers
    text = "".join(
        char for char in text if not char.isdigit()
    )

    # 4. Remove emojis and non-ASCII characters
    text = "".join(
        char for char in text if char.isascii()
    )

    # 5. Tokenization
    words = word_tokenize(text)

    # 6. Remove stopwords
    cleaned_words = [
        word for word in words if word not in stop_words
    ]

    # 7. Join words
    return " ".join(cleaned_words)


# Test the function
if __name__ == "__main__":

    samples = [
    "I am not happy",
    "I don't love this",
    "I never felt so alone"
]

    for sample in samples:
        print("Original:", sample)
        print("Processed:", preprocess_text(sample))
        print()
