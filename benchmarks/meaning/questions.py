"""Your own paraphrase questions for a store.

Each set is a list of (question, key). Word each question differently from the
note it should find; a hit is a returned note whose text holds the key. The
author's results in the README came from two private note collections, whose
questions are not included.

    python3 benchmarks/meaning/run.py my.engram example --embed fastembed
"""

SETS = {
    "example": [
        ("how do I keep the cat from scratching the sofa", "scratching post"),
        ("when is the car due for its next oil change", "oil change"),
    ],
}
