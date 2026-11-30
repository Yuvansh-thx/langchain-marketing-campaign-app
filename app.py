import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.example_selectors import LengthBasedExampleSelector
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from openai import OpenAI

load_dotenv()

LOCAL_MODELS = ["llama3.2:1b", "qwen2.5:1.5b"]
CLOUD_PRESETS = {
    "Groq (Free tier available)": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.1-8b-instant",
        "suggested_models": ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "suggested_models": ["gpt-4o-mini", "gpt-4o"],
    },
    "Google Gemini (OpenAI endpoint)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.0-flash",
        "suggested_models": ["gemini-2.0-flash", "gemini-2.5-flash"],
    },
    "Custom OpenAI-Compatible": {
        "base_url": "",
        "default_model": "",
        "suggested_models": [],
    },
}

EXAMPLES_BY_AGE = {
    "Kid": [
        {
            "query": "What is a mobile?",
            "answer": "A mobile is a magical device that fits in your pocket, like a mini-enchanted playground!",
        },
        {
            "query": "What are your dreams?",
            "answer": "My dreams are colorful adventures where I become a superhero and have a pet dragon named Sparkles!",
        },
        {
            "query": "What math means to you?",
            "answer": "Math is like a puzzle game full of numbers and shapes that helps me count my toys!",
        },
    ],
    "Adult": [
        {
            "query": "What is a mobile?",
            "answer": "A mobile is a portable communication device used for calls, messaging, internet access, and productivity apps.",
        },
        {
            "query": "What are your dreams?",
            "answer": "My aspirations focus on continuous learning, innovation, and creating meaningful impact.",
        },
        {
            "query": "What math means to you?",
            "answer": "Mathematics is a logical language that helps solve real-world problems and uncover patterns.",
        },
    ],
    "Senior Citizen": [
        {
            "query": "What is a mobile?",
            "answer": "A mobile phone is a handy device that keeps me connected with family through calls, photos, and messages.",
        },
        {
            "query": "What are your dreams?",
            "answer": "I hope to see my grandchildren happy, healthy, and making a positive difference in the world.",
        },
        {
            "query": "Tell me about your friend?",
            "answer": "A true friend is a treasure found amidst the sands of time, standing by your side through thick and thin.",
        },
    ],
}


def get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables first, then Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return default


@st.cache_data(ttl=120, show_spinner=False)
def fetch_cloud_models(api_key: str, base_url: str) -> list[str]:
    """Query the OpenAI-compatible /models endpoint for accessible models."""
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    return sorted(m.id for m in client.models.list().data if getattr(m, "id", None))


def get_llm_response(
    query: str,
    age_option: str,
    tasktype_option: str,
    word_limit: int,
    provider: str,
    model_name: str,
    temperature: float,
    base_url: str,
    api_key: str = "",
) -> str:
    """Build a few-shot prompt tailored to audience age and invoke the LLM."""
    if provider == "Ollama (Local / Remote)":
        llm = ChatOllama(model=model_name, temperature=temperature, base_url=base_url)
    else:
        llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key,
            base_url=base_url or None,
        )

    examples = EXAMPLES_BY_AGE[age_option]
    example_prompt = PromptTemplate(
        input_variables=["query", "answer"],
        template="Question: {query}\nResponse: {answer}",
    )
    example_selector = LengthBasedExampleSelector(
        examples=examples,
        example_prompt=example_prompt,
        max_length=200,
    )
    prompt = FewShotPromptTemplate(
        example_selector=example_selector,
        example_prompt=example_prompt,
        prefix=(
            "Write in the tone of a {template_ageoption} for the task: "
            "{template_tasktype_option}. Keep it around {word_limit} words.\n"
            "Here are style examples:"
        ),
        suffix="\nTopic/Input: {template_userInput}\nResponse:",
        input_variables=[
            "template_userInput",
            "template_ageoption",
            "template_tasktype_option",
            "word_limit",
        ],
        example_separator="\n\n",
    )
    formatted_prompt = prompt.format(
        template_userInput=query,
        template_ageoption=age_option,
        template_tasktype_option=tasktype_option,
        word_limit=word_limit,
    )
    return llm.invoke(formatted_prompt).content


st.set_page_config(page_title="Marketing Campaign App", page_icon="✅", layout="centered")
st.header("Marketing Campaign Generator")
st.caption("Generates tailored marketing copy using LangChain FewShotPromptTemplate.")

default_provider = get_setting("LLM_PROVIDER", "Ollama (Local / Remote)")
provider_options = ["Ollama (Local / Remote)", "Cloud API (OpenAI-Compatible)"]
provider_index = (
    provider_options.index(default_provider)
    if default_provider in provider_options
    else 0
)

with st.sidebar:
    st.subheader("Model Settings")
    provider = st.radio("Provider", provider_options, index=provider_index)
    api_key = ""
    if provider == "Ollama (Local / Remote)":
        default_model = get_setting("OLLAMA_MODEL", "llama3.2:1b")
        idx = LOCAL_MODELS.index(default_model) if default_model in LOCAL_MODELS else 0
        selected_model = st.selectbox("Ollama Model", LOCAL_MODELS, index=idx)
        custom_model = st.text_input("Or custom Ollama model", value="")
        model_name = custom_model.strip() or selected_model
        base_url = st.text_input(
            "Ollama Base URL",
            value=get_setting("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    else:
        preset_name = st.selectbox("Cloud Provider Preset", list(CLOUD_PRESETS.keys()))
        preset = CLOUD_PRESETS[preset_name]
        base_url = st.text_input(
            "API Base URL",
            value=get_setting("OPENAI_BASE_URL", "") or preset["base_url"],
            key=f"base_url_{preset_name}",
        )
        api_key = st.text_input(
            "API Key",
            value=get_setting("OPENAI_API_KEY", ""),
            type="password",
        )
        available_models = list(preset["suggested_models"])
        if api_key.strip():
            try:
                live = fetch_cloud_models(api_key.strip(), base_url.strip())
                if live:
                    available_models = live
            except Exception:
                pass
        default_cloud = get_setting("CLOUD_MODEL", "") or preset["default_model"]
        if available_models:
            idx = available_models.index(default_cloud) if default_cloud in available_models else 0
            selected_cloud = st.selectbox("Model", available_models, index=idx, key=f"sel_{preset_name}")
            custom_cloud = st.text_input("Or custom model ID", value="", key=f"cust_{preset_name}")
            model_name = custom_cloud.strip() or selected_cloud
        else:
            model_name = st.text_input("Model Name", value=default_cloud, key=f"mod_{preset_name}")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)

with st.form("marketing_form"):
    form_input = st.text_area("Enter product or topic", height=160)
    tasktype_option = st.selectbox(
        "Action to perform",
        ("Write a sales copy", "Create a tweet", "Write a product description"),
    )
    age_option = st.selectbox(
        "Target audience tone",
        ("Kid", "Adult", "Senior Citizen"),
    )
    word_limit = st.slider("Word limit", 10, 200, 50)
    submit = st.form_submit_button("Generate")

if submit:
    if not form_input.strip():
        st.warning("Please enter a product or topic first.")
    elif provider != "Ollama (Local / Remote)" and not api_key.strip():
        st.warning("Please enter an API key in the sidebar or Secrets.")
    else:
        try:
            with st.spinner(f"Generating with {model_name}..."):
                output = get_llm_response(
                    query=form_input.strip(),
                    age_option=age_option,
                    tasktype_option=tasktype_option,
                    word_limit=word_limit,
                    provider=provider,
                    model_name=model_name.strip(),
                    temperature=temperature,
                    base_url=base_url.strip(),
                    api_key=api_key.strip(),
                )
            st.subheader("Generated Copy:")
            st.write(output)
        except Exception as exc:
            st.error(f"Generation failed: {exc}")
