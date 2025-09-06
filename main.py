from transformers import pipeline

def perform_ner(text):
    """
   NER
    """
    ner_pipeline = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
    return ner_pipeline(text)

def summarize_text(text):
    """Test Summarization
    """
    summarizer = pipeline("text2text-generation", model="t5-small")
    return summarizer(f"summarize: {text}", max_length=130, min_length=30, do_sample=False)

def translate_en_to_kn(text):
    """
    Machine Translation
    """
    translator = pipeline("translation", model="Helsinki-NLP/opus-mt-en-kn")
    return translator(text)

if __name__ == "__main__":
    # Example texts for demonstration
    ner_text = "Barack Obama was the 44th President of the United States."
    summary_text = "Natural language processing (NLP) is a subfield of linguistics, computer science, and artificial intelligence concerned with the interactions between computers and human language, in particular how to program computers to process and analyze large amounts of natural language data."
    translation_text = "Hello, how are you?"

    print("NER Results:")
    print(perform_ner(ner_text))

    print("\nSummarization Result:")
    print(summarize_text(summary_text))

    print("\nTranslation Result:")
    print(translate_en_to_kn(translation_text))
