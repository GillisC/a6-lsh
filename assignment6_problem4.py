#!/usr/bin/env python3

import numpy as np
import numpy.typing as npt
import pandas as pd
import csv
import argparse
import time
from operator import itemgetter

from assignment6_problem1 import normalize as norm

def load_glove(filename):
    """
    Loads the glove dataset. Returns three things:
    A dictionary that contains a map from words to rows in the dataset.
    A reverse dictionary that maps rows to words.
    The embeddings dataset as a NumPy array.
    """
    df = pd.read_table(filename, sep=' ', index_col=0, header=None,
                           quoting=csv.QUOTE_NONE)
    word_to_idx = dict()
    idx_to_word = dict()
    for (i,word) in enumerate(df.index):
        word_to_idx[word] = i
        idx_to_word[i] = word
    return (word_to_idx, idx_to_word, df.to_numpy())

def normalize(X):
    """
    Reads an n*d matrix and normalizes all rows to have unit-length (L2 norm)
    
    Implement this function using array operations! No loops allowed.
    """
    return norm(X)

def construct_queries(queries_fn, word_to_idx, X):
    """
    Reads queries (one string per line) and returns:
    - The query vectors as a matrix Q (one query per row)
    - Query labels as a list of strings
    """
    with open(queries_fn, 'r') as f:
        queries = f.read().splitlines()
    Q = np.zeros((len(queries), X.shape[1]))
    for i in range(len(queries)):
        Q[i,:] = X[word_to_idx[queries[i]],:]
    return (Q,queries)

class RandomHyperplanes:
    def __init__(self, D, seed = None):
        self._D = D
        self._seed = seed

    def fit(self, X):
        rng = np.random.default_rng(self._seed)

        d = X.shape[1]

        # Draws D number of random vectors
        self.R = rng.standard_normal(size=(self._D, d))
        # Normalize each vector inside the matrix
        self.R = normalize(self.R) 

    def transform(self, X):
        R_T = np.transpose(self.R)
        X_prime = np.dot(X, R_T)

        return np.where(X_prime > 0, 1, 0)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

class LocalitySensitiveHashing:
    """
    Performs locality-sensitive hashing by projecting unit vectors to binary vectors
    """

    # intended members
    # _D: int number of random hyperplanes
    # _k: int hash function length
    # _L: int number of hash functions (tables)
    # _hash_functions numpy integer array, the actual hash functions
    # _random_hyperplanes: RandomHyperplanes random hyperplanes object
    # _H: list of dicts from binary vectors to sets of integers, hash tables
    # _X: numpy array, the original data
    
    def __init__(self, D, k, L, seed = None):
        """
        Sets the parameters
        - D internal dimensionality (used with random hyperplanes)
        - k length of hash functions (how many elementary hash functions 
          to concatenate)
        - L number of hash tables
        - seed random number generator seed (used for intializing random 
          hyperplanes; also used to seed the random number generator
          for drawing the hash functions)
        """
        self._D = D
        self._k = k
        self._L = L
        rng = np.random.default_rng(seed)
        # draw the hash functions here
        # (essentially, draw a random matrix of shape L*k with values in
        # 0,1,...,D-1)
        self._hash_functions = rng.integers(low=0, high=self._D, size=(self._L, self._k))

        # also initialize the random hyperplanes
        self._random_hyperplanes = RandomHyperplanes(D=D, seed=seed)
        

    def fit(self, X: npt.NDArray[np.float64])->None:
        """
        Fit random hyperplanes
        Then project the dataset into binary vectors
        Then hash the dataset L times into the L hash tables
        """
        self._X = X
        R = self._random_hyperplanes.fit_transform(X)

        self._H = [dict() for _ in range(self._L)]

        for l in range(self._L):
            # retrieve the l:th hash_function
            hash_func = self._hash_functions[l]
            
            bits = R[:, hash_func]
            
            for i, row in enumerate(bits):
                key = tuple(row)
                if key not in self._H[l]:
                    self._H[l][key] = set()

                self._H[l][key].add(i)


    def query(self, q: npt.NDArray[np.float64])->npt.NDArray[np.int64]:
        """
        Queries one vector
        Returns the *indices* of the nearest neighbors in descending order
        That is, if the returned array is I, then X[I[0]] is the nearest 
        neighbor (if the vector was member of the dataset, then typically 
        this would be itself), X[I[1]] the second nearest etc.
        """

        # Project the query into a binary vector
        # Then hash it L times
        # Collect all indices from the hash buckets
        # Then compute the dot products with those vectors
        # Finally sort results in *descending* order and return the indices
        Q = self._random_hyperplanes.transform(q)
        candidates = set()

        for l in range(self._L):
            hash_func = self._hash_functions[l]
            key = tuple(Q[hash_func])

            if key in self._H[l]:
                candidates.update(self._H[l][key])

        if len(candidates) == 0:
            return np.array([], dtype=np.int64)

        candidate_indices = list(candidates)
        candidate_vectors = self._X[candidate_indices]
        similarities = np.dot(candidate_vectors, q)

        sorted_indices = np.argsort(-similarities)
        sorted_candidate_indices = np.array(candidate_indices)[sorted_indices]
        return sorted_candidate_indices


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-D', help='Random hyperplanes dimension', type=int,
                            required = True)
    parser.add_argument('-k', help='Hash function length', type=int,
                            required = True)
    parser.add_argument('-L', help='Number of hash tables (functions)', type=int,
                            required = True)
    parser.add_argument('dataset', help='Glove dataset filename',
                            type=str)
    parser.add_argument('queries', help='Queries filename', type=str)
    args = parser.parse_args()
    
    (word_to_idx, idx_to_word, X) = load_glove(args.dataset)

    X = normalize(X)

    (Q,queries) = construct_queries(args.queries, word_to_idx, X)

    t1 = time.time()
    lsh = LocalitySensitiveHashing(args.D, args.k, args.L, 1234)
    
    t2 = time.time()    
    lsh.fit(X)
    
    t3 = time.time()
    neighbors = list()
    for i in range(Q.shape[0]):
        q = Q[i,:]
        I = lsh.query(q)
        neighbors.append([idx_to_word[i] for i in I][1:4])
    t4 = time.time()

    print('init took',t2-t1)
    print('fit took', t3-t2)
    print('query took', t4-t3)
    print('total',t4-t1)

    for i in range(Q.shape[0]):
        print(f'{queries[i]}: {" ".join(neighbors[i])}') 


