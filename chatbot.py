import sys
import mlx.core as mx
from mlx_lm import load, stream_generate

MODEL_NAME = "sarvamai/sarvam-1"

def main():
    print(f"Loading {MODEL_NAME} natively via MLX (optimized for Apple Silicon)...")
    
    try:
        # Load the model and tokenizer natively using MLX
        model, tokenizer = load(MODEL_NAME)
    except Exception as e:
        print(f"Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\nModel loaded successfully! Type 'exit' or 'quit' to stop.\n")
    
    # Use the official chat template with a strong English-enforcing system prompt
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant. You must always reply in English unless the user explicitly asks you to speak in another language."}
    ]

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
            
            if not user_input.strip():
                continue

            # Append user message to history
            messages.append({"role": "user", "content": user_input})
            
            # Apply the model's specific chat template to get the raw text prompt
            prompt = tokenizer.apply_chat_template(
                messages, 
                add_generation_prompt=True, 
                tokenize=False
            )

            print("Assistant: ", end="", flush=True)
            
            response = ""
            # Generate response via efficient native MLX streaming
            for response_chunk in stream_generate(model, tokenizer, prompt, max_tokens=1024):
                text = response_chunk.text
                if any(stop_token in text for stop_token in ["</s>", "<s>", "[INST]", "[/INST]"]):
                    for stop_token in ["</s>", "<s>", "[INST]", "[/INST]"]:
                        text = text.replace(stop_token, "")
                    if text.strip():
                        print(text, end="", flush=True)
                        response += text
                    break
                    
                print(text, end="", flush=True)
                response += text
            
            print("\n")
            
            # Update history with the assistant's response
            messages.append({"role": "assistant", "content": response})

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nAn error occurred during generation:")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
