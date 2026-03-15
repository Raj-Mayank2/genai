from transformers import pipeline

class SummarizerEngine:
    def __init__(self, model_name="facebook/bart-large-cnn"):
        """Initialize the model once to save memory and time."""
        print(f"--- Initializing Model: {model_name} ---")
        # device=-1 uses CPU, device=0 would use GPU if available
        self.summarizer = pipeline("summarization", model=model_name, device=-1)

    def generate_summary(self, text, max_len=150, min_len=50):
        """Generates a summary based on provided constraints."""
        # AI models have token limits (usually 1024). We truncate if it's too long.
        summary = self.summarizer(
            text, 
            max_length=max_len, 
            min_length=min_len, 
            do_sample=False,
            truncation=True
        )
        return summary[0]['summary_text']