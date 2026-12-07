import re

import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

documents = [
    """
    From my observations, models tend to translate Luganda proverbs into English by focusing mainly on the direct or literal meaning of the words, preserving the original expressions as closely as possible without necessarily capturing the deeper or figurative meaning intended in the proverb  leads to the loss or distortion of several aspects of the original Luganda meaning.
    The six aspects I identified during my review are:
    Figurative Meaning: Models translate the words literally but fail to capture the deeper message or lesson conveyed by the proverb.
    Cultural Context:** Models lose cultural references, traditions, beliefs and social experiences embedded in the original Luganda proverb.
    Symbolism: Models translate animals, objects and everyday activities literally without recognising what they represent or symbolise in Ganda culture.
    Implied Meaning: Models fail to capture underlying advice, warnings, criticism or moral lessons that are not explicitly stated.
    Ambiguity: Models settle on one interpretation of a proverb while overlooking other possible meanings or interpretations.
    Tone and Intention: Models fail to preserve humour, irony, sarcasm and indirect criticism, sometimes changing the speaker's original intention.
    """,
    """
    Oh this I need to go back and think a little.
    Sometimes models get lost on literal meaning, cultural understanding..word play, correlation to events and exact meanings. Gikuyu is very convoluted, phrases in general they don't mean exactly what they say.
    A model can even miss out on a twist on a word that makes sense in the real world spoken version.
    I would need to go back and check all phrases but in general. Models miss on cultural grounding, local context,word play,and societal context. They are all related.
    For instance search
    Kana ka nikora kona kora kora nako kana ka nikora kona kora
    Although this is a tongue twister no model can get it right yet.
    """,
    """
    The development of a local Ekegusii–English machine translation system presents several challenges related to data availability, language structure, preprocessing, model development and evaluation. The key challenges are outlined below.

    1. Limited Availability of Training Data

    The dataset available for the project contains only 40 records. This is a very small amount of parallel Ekegusii–English data for machine translation. It limits the model’s ability to learn different vocabulary, sentence structures and grammatical patterns. As a result, the model may memorize the available examples instead of learning how to translate new sentences accurately.

    2. Linguistic Complexity of Ekegusii

    Ekegusii has grammatical structures that differ from English. Words may contain prefixes, suffixes and other elements that carry grammatical information. The model must understand how words relate to one another within a sentence, rather than translating each word independently. Failure to capture these relationships can result in grammatically incorrect or unnatural translations.

    3. Word Segmentation and Morphological Analysis

    Some Ekegusii words contain several meaningful linguistic components. The dataset includes a morpheme_breaks field intended to represent word segmentation or morphological decomposition. The model must learn how these components contribute to the meaning of a complete word. Incorrect or inconsistent segmentation can affect tokenization and the model’s ability to recognize related word forms.

    4. Ambiguity and Cultural Interpretation

    Some Ekegusii expressions, especially proverbs, carry cultural meanings that cannot be captured through literal word-for-word translation. For example, “Obosio tibogendereria omotwe” is represented in the dataset as “The face does not lead the head.” The system may translate the individual words but fail to communicate the intended message or cultural meaning.

    5. Data Inconsistency and Preprocessing

    processed. For example, the dataset contains variations such as “Enyang’au” and “enyang au”. A tokenizer may treat these forms as different tokens even when they are intended to represent the same word. Such inconsistencies can create a fragmented vocabulary and reduce translation consistency.

    6. Duplicate Records and Data Leakage

    The dataset contains repeated Ekegusii sentences. If identical or closely related sentences appear in both the training and testing sets, the model may appear to perform well because it has already encountered those examples. This can make the evaluation results misleading. Duplicate checking and a careful separation of training and testing data are therefore necessary.

    7. Computational and Hardware Limitations

    More complex machine learning models, particularly transformer-based models, can require substantial processing power, RAM and GPU memory. Limited computer resources may lead to slow training, memory errors or restrictions on the size of the model that can be used. These are potential limitations and should only be reported as experienced problems if they occurred during the actual implementation.

    8. Difficulty Evaluating Translation Accuracy

    Translation quality involves more than matching individual words. A translation may be understandable but fail to preserve the original meaning, grammar or cultural context. Automated evaluation measures such as BLEU may not fully capture these aspects, particularly when different English expressions can communicate the same meaning. Human assessment by fluent Ekegusii speakers is therefore important.
    """
]

def extract_sentences(doc:str):
    raw_chunks = [part.strip() for part in re.split(r'[.\r\n]+', doc) if part.strip()]
    sentences = []

    for chunk in raw_chunks:
        cleand = chunk.strip()
        if len(cleand) > 0:
            sentences.append(cleand)

    return sentences

def normalize_sum_to_one(vec):
  vec = np.asarray(vec, dtype=float)
  total = vec.sum()
  return vec / total if total > 0 else vec

def score_sentence_for_topic(
    documents:list[str],
    vectorizer,
    lda_model,
    doc_topic_dist,
    topic_idx,
    top_k_words
):
    vocab = vectorizer.get_feature_names_out()
    topic_weights = normalize_sum_to_one(lda_model.components_[topic_idx])
    top_words = [
        vocab[i] for i in top_k_words(
            lda_model.COMPONENTS_[topic_idx], top_k_words
        )
    ]

    ranked_sentences = []
    for doc_idx, doc in enumerate(documents):
        doc_weight = doc_topic_dist[doc_idx][topic_idx]
        for sentence in extract_sentences(doc):
            sent_dtm = vectorizer.transfrom([sentence])
            _, active_term_indices = np.nonzero(sent_dtm)
            word_score = np.sum(
                topic_weights[idx] for idx in active_term_indices
            )
            final_score = word_score * doc_weight

            ranked_sentences.append((final_score, sentence))
    ranked_sentences = sorted(
        ranked_sentences,
        key=lambda x: x[0],
        reverse=True
    )
    return top_words, ranked_sentences

def LDA(documents:list[str]=documents, num_topics:int=3, top_k_words:int=5, top_k_sentences:int=2):
    vectorizer = CountVectorizer(max_df=0.95, min_df=1, stop_words="english")
    dtm = vectorizer.fit_transform(documents)

    lda = LatentDirichletAllocation(n_components=num_topics, random_state=42)
    doc_topic_dist = lda.fit(dtm)

    for topic_idx in range(num_topics):
        top_words, ranked_sentences = score_sentence_for_topic(
            documents=documents,
            vectorizer=vectorizer,
            lda_model=lda,
            doc_topic_dist=doc_topic_dist,
            topic_idx=topic_idx,
            top_k_words=top_k_words
        )
        summary_sentences = [
            sent for (score,sent) in ranked_sentences[0:top_k_sentences]
        ]
        print(f"Topic: {topic_idx+1}: {', '.join(top_words)}")

        for sent in summary_sentences:
            print(f"-{sent}\n")

if __name__ == "__main__":
    print(LDA(documents=documents, num_topics=3))
