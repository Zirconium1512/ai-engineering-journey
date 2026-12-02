import numpy as np
from ai_engineering_journey.text_tools import clean_words
from ai_engineering_journey.vectors import normalise, normalise_rows
#   dimensions:          [cleanliness, food, staff, location]
WORD_VECTORS = {
    "clean":      [0.9, 0.0, 0.1, 0.0],
    "spotless":   [1.0, 0.1, 0.0, 0.0],
    "tidy":       [0.8, 0.0, 0.0, 0.1],
    "dirty":      [-0.9, 0.0, 0.0, 0.0],
    "filthy":     [-1.0, -0.1, 0.0, 0.0],
    "breakfast":  [0.0, 1.0, 0.1, 0.0],
    "buffet":     [0.1, 0.9, 0.0, 0.0],
    "delicious":  [0.0, 0.9, 0.1, 0.0],
    "cold":       [-0.1, -0.6, 0.0, 0.0],
    "friendly":   [0.0, 0.1, 0.9, 0.0],
    "helpful":    [0.1, 0.0, 0.8, 0.0],
    "rude":       [0.0, 0.0, -0.9, 0.0],
    "central":    [0.0, 0.0, 0.0, 0.9],
    "station":    [0.0, 0.0, 0.0, 0.8],
    "noisy":      [-0.2, 0.0, 0.0, -0.5],
    "quiet":      [0.2, 0.0, 0.0, 0.5],
}

REVIEWS = [
    ("r1", "Spotless room and delicious breakfast"),
    ("r2", "Dirty bathroom, rude staff"),
    ("r3", "Friendly and helpful staff"),
    ("r4", "Central location near the station"),
    ("r5", "Cold breakfast buffet"),
    ("r6", "Clean and quiet room"),
    ("r7", "Filthy carpet, noisy street"),
    ("r8", "Helpful staff, delicious buffet"),
]

TEST_QUERIES = [
    ("clean tidy room", "r6"),
    ("tasty breakfast", "r1"),       # careful: "tasty" isn't in the vocabulary
    ("staff were friendly", "r3"),
    ("near the train station", "r4"),
    ("dirty and noisy", "r7"),
]

class VectorIndex:
    """Stores normalised vectors with ids and finds the most similar ones to a query."""
    def __init__(self, ids: list[str], vectors: np.ndarray):
        """Checks the input, then normalises every vector once and stores the result"""
        if vectors.ndim != 2:
            raise ValueError("The vector is not 2D.")
        if len(ids) != vectors.shape[0]:
            raise ValueError("The number of IDs don't match the number of vector rows.")
        if len(ids) != len(set(ids)):
            raise ValueError("There are duplicate IDs.")
        self.ids = list(ids)
        self.normalised_vectors = normalise_rows(vectors)
    
    def __len__(self) -> int:
        """Called by len(VectorIndex)."""
        return self.normalised_vectors.shape[0]
    
    def search(self, query: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        """Normalise the query. Then find the dot product(score).
        Collects (ID,score) pairs, sorts them and then returns top_k pairs.
        
        Raises:
                ValueError: if the query has zero length or if the query's length doesn't match the normalised_vectors's dimensions."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if query.ndim != 1:
            raise ValueError("The query is not 1D.")
        if query.shape[0] != self.normalised_vectors.shape[1]:
            raise ValueError("The query's length doesn't match the stored vectors' dimension.")
        top_k = min(top_k, len(self))
        normalised_query = normalise(query)
        scores = self.normalised_vectors @ normalised_query
        top_unsorted = np.argpartition(scores, -top_k)[-top_k:]
        top_sorted = top_unsorted[np.argsort(scores[top_unsorted])[::-1]]
        top_ids = [self.ids[index] for index in top_sorted]
        return list(zip(top_ids,scores[top_sorted].tolist()))

def embed(text: str, word_vectors: dict[str, np.ndarray]) -> np.ndarray:
    """Turn the given text into one vector.
    Raises:
            ValueError: If none of the words are in the word vectors."""
    words = clean_words(text)
    known_words = [word for word in words if word in word_vectors]
    if len(known_words) == 0:
        raise ValueError("None of the words in the given text is known")
    known_words_vectors = np.array([word_vectors[word] for word in known_words])
    return np.mean(known_words_vectors, axis = 0)

def search_text(query_text: str, index: VectorIndex, word_vectors: dict[str, np.ndarray], top_k: int =3) -> list[tuple[str, float]]:
    """Search the index using text instead of a vector."""
    query_vector = embed(query_text,word_vectors)
    return  index.search(query_vector,top_k)

def hit_rate_at_k(test_queries: list[tuple[str, str]], index: VectorIndex, word_vectors: dict[str, np.ndarray], k: int) -> float:
    """Returns the hit_rate@k for a list of test_queries.
    Raises:
        ValueError: If test_queries is empty."""
    if len(test_queries) == 0:
        raise ValueError("The test_queries is empty.")
    hits = 0

    for query_text,expected_id in test_queries:
        results = search_text(query_text, index, word_vectors, k)
        result_ids = [review_id for review_id,score in results]
        if expected_id in result_ids:
            hits+=1

    return hits/len(test_queries)