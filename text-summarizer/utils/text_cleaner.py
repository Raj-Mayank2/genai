import re

def clean_input_text(text):
    """Basic cleaning to help the AI focus on the content."""
    # Remove multiple spaces/newlines
    text = re.sub(r'\s+', ' ', text)
    # Strip leading/trailing whitespace
    return text.strip()