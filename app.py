import os
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_ID = "openai-community/gpt2"
APP_DIR = Path(__file__).resolve().parent
DEFAULT_ADAPTED_MODEL_DIR = Path(
    os.environ.get("STUDY_TIP_MODEL_DIR", "lab_outputs/study_tip_gpt2")
)

TRAINING_TOPICS = [
    "Recursion",
    "Matrices",
    "Binary Search",
    "Time Complexity",
    "Pointers",
    "Sorting",
    "Big O Notation",
]


@st.cache_resource(show_spinner=False)
def load_model(model_id: str, device_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id)
    model.to(device_name)
    model.eval()
    return model, tokenizer


def generate_tip(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    topic: str,
    device_name: str,
    max_new_tokens: int,
    use_sampling: bool,
    temperature: float,
) -> str:
    prompt = f"Topic: {topic.strip()}\nStudy tip:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device_name)

    generation_options = {
        "max_new_tokens": max_new_tokens,
        "do_sample": use_sampling,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if use_sampling:
        generation_options["temperature"] = temperature

    with torch.inference_mode():
        output = model.generate(**inputs, **generation_options)

    generated_tokens = output[0, inputs.input_ids.shape[1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


st.set_page_config(
    page_title="StudySpark | AI Study Tips",
    page_icon="📚",
    layout="centered",
)

st.title("📚 StudySpark")
st.markdown("### Turn a tough computer science topic into a practical study tip.")
st.caption("Powered by GPT-2, adapted in this project to generate concise study advice.")

with st.sidebar:
    st.header("Generation settings")
    adapted_dir_text = st.text_input(
        "Fine-tuned model folder",
        value=str(DEFAULT_ADAPTED_MODEL_DIR),
        help="Defaults to the checkpoint folder used by the project notebook.",
    )
    max_new_tokens = st.slider("Tip length", min_value=16, max_value=80, value=40)
    use_sampling = st.checkbox("Use creative sampling", value=False)
    temperature = st.slider(
        "Creativity",
        min_value=0.1,
        max_value=1.5,
        value=0.7,
        step=0.1,
        disabled=not use_sampling,
    )

adapted_dir = Path(adapted_dir_text).expanduser()
if not adapted_dir.is_absolute():
    adapted_dir = APP_DIR / adapted_dir
use_adapted = adapted_dir.is_dir()
selected_model = str(adapted_dir) if use_adapted else BASE_MODEL_ID
device_name = "cuda" if torch.cuda.is_available() else "cpu"

if use_adapted:
    st.success(f"Fine-tuned project model found. Running on **{device_name.upper()}**.")
else:
    st.info(
        "No fine-tuned checkpoint was found, so the app will use base GPT-2. "
        "Train the model with the notebook or set the checkpoint folder in the sidebar."
    )

tab_generate, tab_about = st.tabs(["Generate a tip", "About this project"])

with tab_generate:
    topic_choice = st.selectbox("Choose a topic", ["Custom topic"] + TRAINING_TOPICS)
    if topic_choice == "Custom topic":
        topic = st.text_input(
            "Enter a topic",
            placeholder="For example: Dynamic Programming",
        )
    else:
        topic = topic_choice

    if st.button("Generate study tip", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Enter a topic or choose one from the list.")
        else:
            with st.spinner("Loading GPT-2 and writing your study tip..."):
                model, tokenizer = load_model(selected_model, device_name)
                tip = generate_tip(
                    model,
                    tokenizer,
                    topic,
                    device_name,
                    max_new_tokens,
                    use_sampling,
                    temperature,
                )
            st.subheader(f"Study tip for {topic.strip()}")
            if tip:
                st.write(tip)
            else:
                st.warning(
                    "The model returned an empty tip. Try a more specific topic or "
                    "increase the tip length."
                )

with tab_about:
    st.subheader("What this app does")
    st.write(
        "This project adapts GPT-2 on computer science topic-and-tip examples, "
        "then uses the prompt format `Topic: … / Study tip:` to generate advice "
        "for familiar or new topics."
    )
    st.markdown(
        """
        **Model selection**
        - If the fine-tuned checkpoint folder exists, the app loads it.
        - Otherwise, the app uses the original GPT-2 model from Hugging Face.
        - The first generation downloads model files if they are not already cached.

        **Device:** `{}`  
        **Checkpoint folder:** `{}`
        """.format(device_name.upper(), adapted_dir)
    )
