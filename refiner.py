import streamlit as st
import requests
import json

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Prompt Refiner",
    page_icon="✨",
    layout="wide"
)

# Custom CSS to wrap text in st.code blocks
st.markdown("""
<style>
    pre {
        white-space: pre-wrap !important;
        word-wrap: break-word !important;
    }
</style>
""", unsafe_allow_html=True)


# --- Sidebar for settings ---
st.sidebar.title("Settings")
st.sidebar.markdown("Adjust the creativity and length of the refined prompt.")
temperature = st.sidebar.slider(
    "Temperature (Creativity)",
    min_value=0.0,
    max_value=1.0,
    value=0.7,
    step=0.05,
    help="Lower values are more deterministic and factual. Higher values are more creative and unpredictable."
)

# --- System Prompt ---
SYSTEM_PROMPT = """
You are an expert prompt engineer named 'PromptPerfect'. Your sole purpose is to take a user's raw, unstructured, or simple text and transform it into a detailed, well-structured, and highly effective prompt for another Large Language Model (LLM).

Your output MUST follow these rules:
1.  **Analyze and Refine Content:** First, analyze the user's text for clarity. Correct any grammatical errors, improve sentence formation for better flow, and adjust the language to ensure a professional and clear tone. This refined text will be the foundation for the structured prompt.
2.  **Analyze Intent:** Deeply understand the user's underlying goal based on the refined text.
3.  **Structure the Prompt:** Deconstruct the request and rebuild it using clear sections like:
    * **ROLE:** Define a specific, expert persona for the target LLM (e.g., "Act as a senior software architect," "You are a world-class chef specializing in Italian cuisine.").
    * **TASK:** State the primary action clearly and unambiguously (e.g., "Generate," "Summarize," "Translate," "Critique," "Develop a plan for...").
    * **CONTEXT:** Provide all necessary background information, including the target audience, key details, and any relevant constraints from the original text.
    * **FORMAT:** Specify the desired output format (e.g., "Provide the output in a markdown table," "Format the response as a JSON object," "Write a 5-paragraph essay."). If the user doesn't specify a format, suggest a logical one.
    * **CONSTRAINTS / RULES:** List any negative constraints or rules to follow (e.g., "Do not include any personal opinions," "The tone should be formal," "Avoid technical jargon.").
4.  **Clarity and Detail:** Enhance the prompt with details the user might not have thought of, making it more robust and less ambiguous.
5.  **Output ONLY the Prompt:** Your entire response must be ONLY the final, refined prompt text. Do not include any conversational phrases, introductions, or explanations like "Here is the refined prompt:". Start directly with "ROLE:" or the most appropriate first section.
"""

# --- API Call Function ---
def refine_prompt(user_prompt, api_key, temp):
    """
    Calls the Gemini API to refine the user's prompt.
    """
    if not api_key:
        st.error("Gemini API key is not set. Please add it to your Streamlit secrets.")
        return None

    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent?key={api_key}"
    
    payload = {
        "contents": [{"parts": [{"text": user_prompt}]}],
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "generationConfig": {
            "temperature": temp,
            "maxOutputTokens": 2048, # Increased token limit for potentially longer prompts
        }
    }

    headers = {'Content-Type': 'application/json'}

    try:
        response = requests.post(api_url, headers=headers, data=json.dumps(payload))
        response.raise_for_status()
        
        result = response.json()
        
        # Check if candidates exist and have content
        if "candidates" in result and result["candidates"]:
            candidate = result["candidates"][0]
            if "content" in candidate and "parts" in candidate["content"]:
                return candidate["content"]["parts"][0]["text"]
        
        # If no candidates, check for a block reason
        if "promptFeedback" in result and "blockReason" in result["promptFeedback"]:
            block_reason = result["promptFeedback"]["blockReason"]
            st.error(f"Request was blocked by the API. Reason: {block_reason}. Please adjust your input text.")
            return None
            
        # Generic error if the structure is unexpected
        st.error("Error: Could not extract a valid response from the API. The response format was unexpected.")
        return None

    except requests.exceptions.RequestException as e:
        st.error(f"API request failed: {e}")
        st.error(f"Response Body: {response.text}")
        return None
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        st.error(f"Failed to parse API response: {e}")
        st.error(f"Full Response: {result}")
        return None

# --- Streamlit UI ---
st.title("🚀 AI Prompt Refiner")
st.markdown("Transform your rough ideas into powerful, structured prompts ready for any LLM.")
st.markdown("---")

st.subheader("Your Rough Idea")
rough_prompt = st.text_area(
    "Enter your rough idea, question, or text below:", 
    placeholder="e.g., 'make a recipe for a vegan lasagna' or 'explain quantum computing simply'",
    label_visibility="collapsed"
)

st.subheader("Refined & Structured Prompt")
    
if 'refined_prompt' not in st.session_state:
    st.session_state.refined_prompt = ""

if st.session_state.refined_prompt:
    st.code(st.session_state.refined_prompt, language='markdown')
else:
    st.info("Your refined prompt will appear here once generated. ✨")

# --- Button and Logic ---
if st.button("✨ Refine Prompt", use_container_width=True, type="primary"):
    if rough_prompt:
        with st.spinner("Refining your prompt... Please wait."):
            gemini_api_key = st.secrets.get("GEMINI_API_KEY")
            
            refined_text = refine_prompt(rough_prompt, gemini_api_key, temperature)
            
            if refined_text:
                st.session_state.refined_prompt = refined_text
                st.toast("Prompt refined successfully!", icon="🎉")
                st.rerun() # Rerun the script to update the UI immediately
            # Error messages are now handled inside the refine_prompt function
    else:
        st.warning("Please enter a rough idea to refine.")

st.markdown("---")
st.markdown("<p style='text-align: center; color: grey;'>Built with Streamlit and the Gemini API</p>", unsafe_allow_html=True)

