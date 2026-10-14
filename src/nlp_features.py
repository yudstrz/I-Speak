import re
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords, wordnet as wn
from nltk import ngrams
from textblob import TextBlob

from src.constants import (
    get_data_path,
    valid_bigrams,
    valid_trigrams,
    valid_fourgrams,
    LINKING_WORDS,
    DISCOURSE_MARKERS,
    FILLED_PAUSES
)

def download_nltk_resources():
    """Ensure required NLTK resources are available locally without redundant network requests"""
    resources = [
        ('tokenizers/punkt', 'punkt'),
        ('tokenizers/punkt_tab', 'punkt_tab'),
        ('corpora/stopwords', 'stopwords'),
        ('corpora/wordnet', 'wordnet')
    ]
    for data_path, package_name in resources:
        try:
            nltk.data.find(data_path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                pass
    return True

def load_reference_data():
    """Load reference CEFR and Idioms datasets with pre-indexed dictionary lookups"""
    try:
        cefr_path = get_data_path('English_CEFR_Words.csv')
        if cefr_path.exists():
            try:
                cefr_df = pd.read_csv(cefr_path, delimiter=';', names=['Headword', 'CEFR'], skiprows=1)
                cefr_df['Headword'] = cefr_df['Headword'].str.lower()
                cefr_df = cefr_df.dropna()
                cefr_dict = dict(zip(cefr_df['Headword'], cefr_df['CEFR']))
            except Exception:
                cefr_df = pd.DataFrame(columns=['Headword', 'CEFR'])
                cefr_dict = {}
        else:
            cefr_df = pd.DataFrame(columns=['Headword', 'CEFR'])
            cefr_dict = {}
        
        idioms_path = get_data_path('idioms_english.csv')
        if idioms_path.exists():
            try:
                df_idioms = pd.read_csv(idioms_path)
                idioms_english = df_idioms['idioms'].dropna().str.lower().tolist()
            except Exception:
                idioms_english = []
        else:
            idioms_english = []
            
        return cefr_df, idioms_english, cefr_dict
    except Exception:
        return pd.DataFrame(columns=['Headword', 'CEFR']), [], {}

def preprocess_text(text: str) -> str:
    """Clean and preprocess text by removing non-alphanumeric punctuation"""
    return re.sub(r'[^\w\s]', '', text.lower())

def tokenize_text(text: str):
    """Tokenize text and keep only alphabetic tokens"""
    try:
        return [token for token in word_tokenize(text) if token.isalpha()]
    except LookupError:
        return [token for token in text.split() if token.isalpha()]

def get_sentence_embedding(sentence: str, sbert):
    """Compute SBERT embedding vector for a sentence"""
    if sbert is not None:
        try:
            return sbert.encode(sentence)
        except Exception:
            return np.zeros(384)
    return np.zeros(384)

def compute_semantic_coherence(text: str, sbert) -> float:
    """Compute mean cosine similarity between adjacent sentences"""
    try:
        try:
            sentences = sent_tokenize(text)
        except LookupError:
            sentences = [s.strip() for s in text.split('.') if s.strip()]
        
        if len(sentences) < 2:
            return 100.0
        
        sims = []
        for i in range(len(sentences) - 1):
            emb1 = get_sentence_embedding(sentences[i], sbert)
            emb2 = get_sentence_embedding(sentences[i + 1], sbert)
            sim = cosine_similarity([emb1], [emb2])[0][0] * 100
            sims.append(sim)
        
        return float(np.mean(sims))
    except Exception:
        return 0.0

def calculate_ttr(text: str):
    """Calculate Type-Token Ratio (TTR)"""
    tokens = re.findall(r'\b\w+\b', text.lower())
    token_count = len(tokens)
    type_count = len(set(tokens))
    ttr = type_count / token_count if token_count > 0 else 0.0
    return token_count, type_count, float(ttr)

def calculate_bert_topic_similarity(original_text: str, reference_text: str, sbert) -> float:
    """Calculate semantic similarity between user transcript and reference topic"""
    try:
        if sbert is not None and original_text.strip() and reference_text.strip():
            embeddings = sbert.encode([original_text, reference_text])
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0] * 100
            return float(similarity)
        return 0.0
    except Exception:
        return 0.0

def linking_discourse_filled_counts(text: str):
    """Detect and count linking words, discourse markers, and filled pauses"""
    text_clean = preprocess_text(text)
    tokens = tokenize_text(text_clean)
    joined = ' '.join(tokens)
    
    linking = {w for w in tokens if w in LINKING_WORDS}
    discourse = {m for m in DISCOURSE_MARKERS if m in joined}
    filled = [f for f in FILLED_PAUSES if re.search(rf"\b{re.escape(f)}\b", joined)]
    
    return {
        "linking_count": len(linking),
        "linking_words_found": list(linking),
        "discourse_count": len(discourse),
        "discourse_markers_found": list(discourse),
        "filled_count": len(filled),
        "filled_pauses_found": filled
    }

def speech_rate(text: str, duration_seconds: float):
    """Compute words per minute (WPM) and words per second (WPS)"""
    words = tokenize_text(text)
    num_words = len(words)
    if duration_seconds <= 0:
        return 0.0, 0.0, num_words
    wps = num_words / duration_seconds
    wpm = (num_words / duration_seconds) * 60.0
    return float(wpm), float(wps), num_words

def grammar_accuracy_textblob(text: str):
    """Estimate grammar accuracy percentage and error counts via TextBlob"""
    try:
        blob = TextBlob(text)
        corrected = blob.correct()
        
        original_words = text.split()
        corrected_words = str(corrected).split()
        
        errors = 0
        for i in range(min(len(original_words), len(corrected_words))):
            if original_words[i].lower() != corrected_words[i].lower():
                errors += 1
        
        errors += abs(len(original_words) - len(corrected_words))
        total_words = len(original_words)
        if total_words == 0:
            return 0.0, 0, 0
            
        correct_words = max(0, total_words - errors)
        accuracy_score = (correct_words / total_words) * 100.0
        return float(accuracy_score), int(errors), total_words
    except Exception:
        return 0.0, 0, 0

def find_idioms_in_text(text: str, idioms_list):
    """Detect matching idioms from reference database"""
    text_lower = text.lower()
    found_idioms = []
    for idiom in idioms_list:
        pattern = r'\b' + re.escape(idiom) + r'\b'
        if re.search(pattern, text_lower):
            found_idioms.append(idiom)
    return found_idioms

def map_words_to_cefr(text: str, cefr_data):
    """Map tokenized words to CEFR levels (A1 to C2) using O(1) dictionary lookups"""
    tokens = [token.lower() for token in tokenize_text(text)]
    if isinstance(cefr_data, dict):
        cefr_dict = cefr_data
    elif hasattr(cefr_data, 'empty') and not cefr_data.empty:
        cefr_dict = dict(zip(cefr_data['Headword'], cefr_data['CEFR']))
    else:
        cefr_dict = {}
    return {word: cefr_dict.get(word, 'UNKNOWN') for word in tokens}

def count_cefr_distribution(word_levels):
    """Count frequency of each CEFR proficiency level"""
    levels = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2', 'UNKNOWN']
    dist = Counter(word_levels.values())
    return {level: dist.get(level, 0) for level in levels}

def count_all_lexical_bundles(text: str):
    """Count matched academic and formulaic lexical bundles (bigrams, trigrams, fourgrams)"""
    try:
        tokens = tokenize_text(text)
        matched_bigrams = [' '.join(gram) for gram in ngrams(tokens, 2) if ' '.join(gram) in valid_bigrams]
        matched_trigrams = [' '.join(gram) for gram in ngrams(tokens, 3) if ' '.join(gram) in valid_trigrams]
        matched_fourgrams = [' '.join(gram) for gram in ngrams(tokens, 4) if ' '.join(gram) in valid_fourgrams]
        
        return {
            "bigram_count": len(matched_bigrams),
            "bigram_matches": matched_bigrams,
            "trigram_count": len(matched_trigrams),
            "trigram_matches": matched_trigrams,
            "fourgram_count": len(matched_fourgrams),
            "fourgram_matches": matched_fourgrams
        }
    except Exception:
        return {
            "bigram_count": 0, "bigram_matches": [],
            "trigram_count": 0, "trigram_matches": [],
            "fourgram_count": 0, "fourgram_matches": []
        }

def count_synonym_variations(text: str):
    """Count synonym variations using WordNet synsets"""
    try:
        tokens = tokenize_text(text)
        lemmas_used = set(tokens)
        variation_count = 0
        synonym_pairs = []
        
        for word in set(tokens):
            synonyms = set()
            try:
                for syn in wn.synsets(word):
                    for lemma in syn.lemmas():
                        name = lemma.name().lower().replace("_", " ")
                        if name != word and name in lemmas_used:
                            synonyms.add(name)
                if synonyms:
                    variation_count += 1
                    synonym_pairs.append((word, list(synonyms)))
            except Exception:
                continue
        
        return int(variation_count), synonym_pairs
    except Exception:
        return 0, []

def get_avg_and_max_tree_depth_simple(text: str):
    """
    Syntactic complexity heuristic estimating depth from clause length and punctuation density.
    Note: Serves as a lightweight proxy for full syntactic parse tree depth.
    """
    try:
        sentences = sent_tokenize(text)
        depths = []
        for sentence in sentences:
            tokens = tokenize_text(sentence)
            depth = len(tokens) / 10 + sentence.count(',') + sentence.count(';') * 2
            depths.append(depth)
        
        if not depths:
            return 0.0, 0.0
        
        avg_depth = sum(depths) / len(depths)
        max_depth = max(depths)
        return float(avg_depth), float(max_depth)
    except Exception:
        return 0.0, 0.0
