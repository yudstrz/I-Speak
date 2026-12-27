from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

def get_model_path(filename: str) -> Path:
    """Return model file path checking models/ first, falling back to root"""
    in_models = MODELS_DIR / filename
    if in_models.exists():
        return in_models
    return BASE_DIR / filename

def get_data_path(filename: str) -> Path:
    """Return dataset file path checking data/ first, falling back to root"""
    in_data = DATA_DIR / filename
    if in_data.exists():
        return in_data
    return BASE_DIR / filename

# ============================================================
# SPEAKING PROMPTS (10 GENERAL TOPICS)
# ============================================================
SPEAKING_PROMPTS = [
    {
        "title": "University courses",
        "prompt": (
            "Talk about the university course you enjoyed the most, describe one course you found difficult, "
            "and explain whether you think universities should focus more on practical skills or theoretical knowledge."
        ),
        "reference": (
            "Talk about university courses, discussing both enjoyable and difficult subjects, "
            "and comparing practical skills versus theoretical knowledge in higher education."
        ),
    },
    {
        "title": "Daily routine and productivity",
        "prompt": (
            "Describe a typical weekday for you, mention one habit that helps you stay productive, "
            "and explain one change you would like to make to your schedule."
        ),
        "reference": (
            "Describe a daily weekday routine, productive habits, time management, "
            "and a personal schedule improvement."
        ),
    },
    {
        "title": "Technology in everyday life",
        "prompt": (
            "Which app or digital tool do you rely on most each day? Explain how it helps you, "
            "and describe one downside of depending heavily on technology."
        ),
        "reference": (
            "Discuss an everyday digital tool or app, its practical benefits, "
            "and the drawbacks of heavy reliance on technology."
        ),
    },
    {
        "title": "Memorable travel experience",
        "prompt": (
            "Talk about a place you visited that left a strong impression on you. "
            "What made it memorable, and would you recommend it to others?"
        ),
        "reference": (
            "Describe a memorable trip or place visited, what made the experience special, "
            "and whether to recommend the destination."
        ),
    },
    {
        "title": "Learning a new skill",
        "prompt": (
            "Describe a skill you learned outside of school or work. "
            "Why did you start learning it, what was challenging, and how has it been useful?"
        ),
        "reference": (
            "Talk about learning a new skill independently, motivation, challenges faced, "
            "and how the skill proved useful."
        ),
    },
    {
        "title": "Remote work and study",
        "prompt": (
            "Do you prefer working or studying from home, in person, or a mix of both? "
            "Give specific reasons and explain how it affects your focus and collaboration."
        ),
        "reference": (
            "Compare remote, in-person, and hybrid work or study, discussing focus, "
            "flexibility, and collaboration with others."
        ),
    },
    {
        "title": "Healthy lifestyle habits",
        "prompt": (
            "What do you do to maintain your physical and mental health during busy weeks? "
            "Explain one simple habit you think more people should adopt."
        ),
        "reference": (
            "Discuss habits for maintaining physical and mental health during busy periods, "
            "such as exercise, sleep, rest, or stress management."
        ),
    },
    {
        "title": "Food and culture",
        "prompt": (
            "Describe a traditional dish or favorite meal from your region or country. "
            "Explain how it is usually served and why it matters to you or your family."
        ),
        "reference": (
            "Talk about a favorite or traditional dish, how it is prepared or served, "
            "and its cultural or personal significance."
        ),
    },
    {
        "title": "Teamwork and communication",
        "prompt": (
            "Think of a time you worked on a team project. What was your role, "
            "what obstacle did the team face, and how did you resolve it together?"
        ),
        "reference": (
            "Describe a teamwork experience, personal role in a group project, "
            "a challenge encountered, and how communication helped solve it."
        ),
    },
    {
        "title": "Goals for the next five years",
        "prompt": (
            "What is one goal you hope to achieve in the next five years? "
            "Explain why it matters to you and what concrete steps you are taking toward it."
        ),
        "reference": (
            "Discuss a five-year personal or career goal, why it is important, "
            "and the practical steps planned to achieve it."
        ),
    },
]

# ============================================================
# CEFR & FEATURE ORDER
# ============================================================
CEFR_MAPPING = {
    0: "A1",
    1: "A2",
    2: "B1",
    3: "B2",
    4: "C1",
    5: "C2"
}

NUMERICAL_FEATURES_ORDER = [
    "Durasi (s)", "MFCC (%)", "Semantic Coherence (%)", "Pause Freq",
    "Token Count", "Type Count", "TTR", "Pitch Range (Hz)",
    "Articulation Rate", "MLR", "Mean Pitch", "Stdev Pitch",
    "Mean Energy", "Stdev Energy", "Num Prominences", 
    "Prominence Dist Mean", "Prominence Dist Std", "WPM", "WPS",
    "Total Words", "Linking Count", "Discourse Count", "Filled Pauses",
    "Topic Similarity (%)", "Grammar Errors", "Idioms Found",
    "CEFR A1", "CEFR A2", "CEFR B1", "CEFR B2", "CEFR C1", "CEFR C2",
    "CEFR UNKNOWN", "Bigram Count", "Trigram Count", "Fourgram Count",
    "Synonym Variations", "Avg Tree Depth", "Max Tree Depth"
]

SUBCONSTRUCTS = {
    "Fluency": ["Total Words", "WPM", "WPS", "Filled Pauses", "MLR", "Pause Freq", "Durasi (s)"],
    "Pronunciation": ["Articulation Rate", "Pitch Range (Hz)", "MFCC (%)"],
    "Prosody": ["Mean Pitch", "Stdev Pitch", "Mean Energy", "Stdev Energy",
                "Num Prominences", "Prominence Dist Mean", "Prominence Dist Std"],
    "Coherence and Cohesion": ["Semantic Coherence (%)", "Discourse Count", "Linking Count"],
    "Topic Relevance": ["Topic Similarity (%)"],
    "Complexity": ["Idioms Found", "Bigram Count", "Trigram Count", "Fourgram Count",
                   "Synonym Variations", "CEFR A1", "CEFR A2", "CEFR B1", "CEFR B2",
                   "CEFR C1", "CEFR C2", "CEFR UNKNOWN", "Avg Tree Depth", "Max Tree Depth",
                   "Token Count", "Type Count", "TTR"],
    "Accuracy": ["Grammar Errors"]
}

MODEL_FILES = {
    "Fluency": "Fluency_rf_classification.h5",
    "Pronunciation": "Pronunciation_rf_classification.h5",
    "Prosody": "Prosody_rf_classification.h5",
    "Coherence and Cohesion": "Coherence_and_Cohesion_rf_classification.h5",
    "Topic Relevance": "Topic_Relevance_rf_classification.h5",
    "Complexity": "Complexity_rf_classification.h5",
    "Accuracy": "Accuracy_rf_classification.h5",
    "CEFR": "CEFR_rf_classification.h5"
}

# ============================================================
# LEXICAL BUNDLES & LINGUISTIC MARKERS
# ============================================================
valid_bigrams = {
    "for example", "in fact", "of course", "such as", "in particular",
    "as well", "due to", "in general", "this means", "this suggests",
    "in conclusion", "as shown", "in short", "in turn", "on average",
    "as expected", "more importantly", "in summary", "at least", "most likely",
    "less than", "more than", "according to", "as noted", "for instance",
    "so that", "such that", "even though", "as a", "on top", "as mentioned",
    "from which", "in contrast", "in addition", "in response", "as discussed",
    "by contrast", "to ensure", "with regard", "with respect", "as stated",
    "in brief", "on purpose", "in effect", "in excess", "in theory",
    "at best", "at worst", "it seems", "it appears",
    "for this", "in spite", "in line", "by using", "on behalf",
    "in favor", "by means", "at times", "among others", "to conclude",
    "on occasion", "it means", "for comparison", "with this",
    "in context", "over time", "in reference", "in depth",
    "in support", "to illustrate", "to emphasize", "for emphasis", "under consideration",
    "above all", "as follows", "more precisely", "more clearly",
    "in reality", "as previously", "at present", "in practice",
    "by definition", "without doubt", "beyond that", "more generally",
    "from there", "with caution", "as required", "in hindsight", "at large"
}

valid_trigrams = {
    "as a result", "on the other", "in terms of", "as well as",
    "one of the", "in order to", "the end of", "the fact that",
    "on the basis", "at the same", "at the end", "in the case",
    "the rest of", "in addition to", "the purpose of", "the use of",
    "the development of", "with respect to", "as a consequence",
    "in the process", "as part of", "due to the", "the nature of",
    "it is important", "it is necessary", "it should be", "the number of",
    "there is a", "there are a", "from the point", "in the context",
    "in the light", "on the part", "at the beginning", "it is possible",
    "it is clear", "it is evident", "according to the", "with regard to"
}

valid_fourgrams = {
    "as a result of", "at the end of", "in the case of", "as can be seen",
    "in the context of", "on the basis of", "at the same time",
    "in terms of the", "in the process of", "with the help of",
    "as a part of", "as shown in figure", "it is important to",
    "in relation to the", "this is due to", "the role of the",
    "as illustrated in figure", "in this study we", "the results of the",
    "it is necessary to", "there is a need", "at the beginning of",
    "one of the most", "from the point of", "with respect to the"
}

LINKING_WORDS = {
    "and", "but", "or", "so", "yet", "for", "nor",
    "because", "since", "as", "due to", "as a result", "therefore", "thus", "hence", "consequently",
    "although", "though", "even though", "whereas", "while", "however", "nevertheless", "nonetheless",
    "on the other hand", "in contrast", "alternatively", "instead",
    "in addition", "furthermore", "moreover", "also", "besides", "not only that", "as well as",
    "indeed", "in fact", "especially", "significantly", "particularly", "above all", "notably",
    "for example", "for instance", "such as", "like", "including", "to illustrate",
    "then", "after that", "before that", "meanwhile", "subsequently", "eventually",
    "at the same time", "finally", "firstly", "secondly", "thirdly", "next", "lastly", "ultimately"
}

DISCOURSE_MARKERS = {
    "you know", "i mean", "like", "well", "actually", "basically", "anyway",
    "to be honest", "frankly", "seriously", "believe me", "i suppose", "i guess",
    "first of all", "secondly", "finally", "to begin with", "in conclusion",
    "on the one hand", "on the other hand", "next", "then", "after that",
    "eventually", "at the same time", "meanwhile", "in the meantime",
    "in fact", "as a matter of fact", "indeed", "certainly", "definitely"
}

FILLED_PAUSES = {
    "um", "uh", "er", "ah", "eh", "hmm", "mm", "umm", "uhh", "ehm",
    "uh-huh", "mm-hmm", "mhm", "huh", "huh?", "huh-uh", "huh-uhh",
    "ugh", "tsk", "huhhh", "hmmm", "huhmm", "uh-huhh", "huhum", "ahh"
}
