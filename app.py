import streamlit as st
import mlx.core as mx
from mlx_lm import load, stream_generate

# Configuration
MODEL_NAME = "sarvamai/sarvam-1"

st.set_page_config(page_title="Sarvam AI", page_icon="✨", layout="wide")

# Inject Custom CSS for Gemini-like UI
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #131314 !important;
        color: #e3e3e3 !important;
    }
    
    /* Hide Streamlit components */
    header {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Centered Column Layout */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 7rem !important;
        max-width: 820px !important;
    }

    /* Title Styling */
    h1 {
        text-align: center;
        color: #e3e3e3;
        font-family: 'Google Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-weight: 500;
        margin-bottom: 2rem;
        font-size: 2.5rem;
    }

    /* Input box container hiding red block */
    [data-testid="stBottomBlockContainer"] {
        background-color: #131314 !important;
        padding-left: 20px !important;
        padding-right: 20px !important;
        padding-bottom: 25px !important;
    }

    /* The input box itself (Pill shape) */
    .stChatInput {
        background-color: #1e1f20 !important;
        border: 1px solid #44474b !important;
        border-radius: 30px !important;
        padding: 5px !important;
        margin: 0 auto !important;
        max-width: 800px !important;
    }

    /* Input text area internally */
    .stChatInput textarea {
        background-color: transparent !important;
        color: #e3e3e3 !important;
        border: none !important;
        box-shadow: none !important;
        font-size: 16px !important;
        padding: 10px 15px !important;
    }
    
    /* Input placeholder styling */
    .stChatInput textarea::placeholder {
        color: #8e8ea0 !important;
    }
    
    /* Avatar tweaks (Optional scaling if desired) */
    [data-testid="chatAvatarIcon-user"] {
        background-color: #1a73e8 !important;
    }
    [data-testid="chatAvatarIcon-assistant"] {
        background-color: transparent !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("✨ Sarvam AI Desk")

# Initialize model in session state so it's only loaded once
@st.cache_resource(show_spinner="Loading model natively via MLX (optimized for Apple Silicon)...")
def get_model():
    model, tokenizer = load(MODEL_NAME)
    return model, tokenizer

try:
    model, tokenizer = get_model()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# Initialize chat history with an English-enforcing system prompt
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful AI assistant. You must always reply in English unless the user explicitly asks you to speak in another language."}
    ]

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    # Skip displaying the hidden system prompt
    if message["role"] == "system":
        continue
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Message Sarvam AI..."):
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        # Format prompt with chat template
        prompt_text = tokenizer.apply_chat_template(
            st.session_state.messages, 
            add_generation_prompt=True, 
            tokenize=False
        )
        
        def generate_response():
            # Stop generation exactly when </s> or <s> or [/INST] is output
            for response_chunk in stream_generate(model, tokenizer, prompt_text, max_tokens=1024):
                text = response_chunk.text
                if any(stop_token in text for stop_token in ["</s>", "<s>", "[INST]", "[/INST]"]):
                    # Clean the token off and break the generator
                    for stop_token in ["</s>", "<s>", "[INST]", "[/INST]"]:
                        text = text.replace(stop_token, "")
                    if text.strip():
                        yield text
                    break
                
                if text:
                    yield text
                    
        # Stream response natively using Streamlit's built-in writer
        full_response = st.write_stream(generate_response())
        
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": full_response})
