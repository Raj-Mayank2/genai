import gradio as gr
from core.engine import SummarizerEngine
from utils.text_cleaner import clean_input_text

# Initialize the engine once globally
# This ensures the 1.6GB model stays in RAM
engine = SummarizerEngine()

def summarize_interface(text, min_length, max_length):
    if not text.strip():
        return "Please enter some text to summarize."
    
    try:
        cleaned = clean_input_text(text)
        summary = engine.generate_summary(cleaned, max_len=max_length, min_len=min_length)
        return summary
    except Exception as e:
        return f"Error: {str(e)}"

# Define the Gradio UI
demo = gr.Interface(
    fn=summarize_interface,
    inputs=[
        gr.Textbox(lines=10, label="Input Text", placeholder="Paste your long article here..."),
        gr.Slider(10, 100, value=30, label="Minimum Summary Length"),
        gr.Slider(120, 500, value=150, label="Maximum Summary Length")
    ],
    outputs=gr.Textbox(label="Generated Summary"),
    title="GenAI Text Summarizer",
    description="A descriptive AI tool using BART-Large-CNN to shorten your long reads. Free and open-source.",
    theme="soft",
    allow_flagging="never"
)

if __name__ == "__main__":
    demo.launch()