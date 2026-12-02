import numpy as np

def normalise(vector: np.ndarray) -> np.ndarray:
    """Return the unit vector pointing in the same direction as `vector`.

    Raises:
        ValueError: if the vector has zero length (it has no direction).
    """
    norm = np.linalg.norm(vector) 
    if norm == 0:                          
        raise ValueError("cannot normalise a zero vector: it has no direction")
    return vector / norm

def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    """Return a copy of `matrix` where every row has length 1.

    Raises:
        ValueError: if any row has zero length (it has no direction).
    """
    lengths = np.linalg.norm(matrix, axis=1)     # one length per row → shape (n,)
    if np.any(lengths == 0):                     # check ALL rows at once
        raise ValueError("cannot normalise a row of all zeros")
    return matrix / lengths[:, np.newaxis]       # (n, d) ÷ (n, 1) → each row ÷ its own length

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return the cosine of the angle between a and b (−1 to 1).
    Raise ValueError if any of the vector's length is 0."""
    length_a = np.linalg.norm(a)
    length_b = np.linalg.norm(b)
    if np.isclose(length_a,0) or np.isclose(length_b,0):
        raise ValueError("Either of the vector has length 0.")
    return (a @ b) / (length_a * length_b)