import re
from typing import List, Dict
import spacy
from openai import OpenAI
import tiktoken
# ======================================================
# SETUP
# ======================================================

client = OpenAI(api_key="Your API Key Here")
nlp = spacy.load("en_core_web_sm")

# ======================================================
# TOKEN COUNTING (NEW - TIKTOKEN)
# ======================================================

def count_tokens(text: str, model: str) -> int:
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))

# ======================================================
# WORD BANKS
# ======================================================

PLEASANTRIES = [
    "please","pls","plz","thank you","thanks","thx","ty",
    "sorry","my bad","apologies","apologize",
    "excuse me","pardon","hi","hello","hey","hiya",
    "good morning","good afternoon","good evening",
    "bye","goodbye","see you","take care",
    "hope this helps","much appreciated",
    "if you dont mind","when you get a chance",
    "just wondering","quick question","no worries","all good","Chatgpt","chatgpt"
]

REQUEST_PHRASES = [
    "can you","could you","would you","will you",
    "i need you to","i want you to",
    "do you mind","is it possible to",
    "can u","could u"
]

MODAL_VERBS = {"can", "could", "would", "will"}

STOP_AND_FILLER_WORDS = {
    "um","uh","er","ah","like","so","well","okay","you know","i mean",
    "kind of","sort of","basically","actually","literally","honestly",
    "a","an","the","or","but","if","as",
    "at","by","for","from","in","into","of","on","onto","to","with",
    "this","that","these","those","it","its","they","them","their",
    "we","us","you","your","i","me","my","he","she","him","her",
    "is","am","are","was","were","be","been","being",
    "do","does","did","have","has","had",
    "just","maybe","probably","really","very","pretty",
    "stuff","things","something","anything","sorry"
}

SMART_CONNECTORS = {"and", "to", "on", "of", "for", "about", "with"}
TRASH_LEFTOVERS = {"there", "much", "so"}

STOP_AND_FILLER_WORDS |= MODAL_VERBS
STOP_AND_FILLER_WORDS -= SMART_CONNECTORS

# ======================================================
# NORMALIZATION
# ======================================================

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def remove_phrases(text: str, phrases: List[str]) -> str:
    for p in sorted(phrases, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(p)}\b", "", text)
    return re.sub(r"\s+", " ", text).strip()

# ======================================================
# CLEAN CORE CONTENT
# ======================================================

def clean_prompt(raw_text: str) -> List[str]:
    text = normalize(raw_text)
    text = remove_phrases(text, PLEASANTRIES)
    text = remove_phrases(text, REQUEST_PHRASES)

    words = text.split()
    cleaned = []

    for w in words:
        if w in TRASH_LEFTOVERS:
            continue
        if w in STOP_AND_FILLER_WORDS:
            continue
        cleaned.append(w)

    return cleaned

# ======================================================
# GRAMMAR SMOOTHING
# ======================================================

def smooth_grammar(words: List[str]) -> str:
    rough = " ".join(words)
    doc = nlp(rough)

    rebuilt = []

    for token in doc:
        if token.pos_ in {"NOUN", "VERB", "PROPN", "ADJ", "ADV","NUM"}:
            rebuilt.append(token.text)
        elif token.text in SMART_CONNECTORS:
            rebuilt.append(token.text)

    return " ".join(rebuilt)

# ======================================================
# MODEL ROUTING (GPT-4 vs GPT-4-MINI)
# ======================================================

def route_model(text: str) -> str:
    words = set(text.lower().split())
    length = len(words)

    # ----------------------
    # SIGNAL BANKS
    # ----------------------
    INSTANT = {
        "fix", "grammar", "spell", "typo", "yes", "no",
        "short", "quick", "caption"
    }

    GENERATE = {
        "generate", "create", "write", "draft", "produce",
        "make", "compose"
    }

    CREATIVE = {
        "story", "poem", "lyrics", "novel", "fiction",
        "dialogue", "plot", "character"
    }

    REASONING = {
        "explain", "why", "how", "compare", "contrast",
        "pros", "cons", "difference", "outline",
        "recommend", "steps"
    }

    MATH = {
        "calculate", "solve", "equation", "formula",
        "probability", "statistics", "derive", "proof"
    }

    CODE = {
        "code", "program", "debug", "script", "function",
        "class", "api", "algorithm", "pipeline"
    }

    HEAVY = {
        "analyze", "optimize", "predict", "forecast",
        "strategy", "simulate", "architecture",
        "tradeoff", "system"
    }

    RESEARCH = {
        "assumptions", "limitations", "uncertainty",
        "ethics", "bias", "long-term", "failure modes"
    }

    # ----------------------
    # SCORING
    # ----------------------
    instant   = len(words & INSTANT)
    generate  = len(words & GENERATE)
    creative  = len(words & CREATIVE)
    reasoning = len(words & REASONING)
    math      = len(words & MATH)
    code      = len(words & CODE)
    heavy     = len(words & HEAVY)
    research  = len(words & RESEARCH)

    if text.count("?") > 1:
        reasoning += 1
    if length > 25:
        heavy += 1
    if length > 40:
        research += 1

    # ----------------------
    # ROUTING (REAL MODELS)
    # ----------------------

    # ⚡ Ultra-light / instant fixes
    if instant > 0 and length <= 7:
        return "gpt-3.5-turbo"

    # 🪶 Simple generation or math
    if generate > 0 and heavy == 0 and reasoning <= 1:
        return "gpt-4o-mini"
    if math > 0 and heavy == 0:
        return "gpt-4o-mini"

    # 🎨 Creative writing (rich language, not deep logic)
    if creative > 0 and heavy == 0 and code == 0:
        return "gpt-4o"

    # 🧩 Normal reasoning / planning
    if reasoning > 0 and heavy == 0 and code == 0:
        return "gpt-4o-mini"

    # 👨‍💻 Coding or systems thinking
    if code > 0:
        return "gpt-4o"

    # 🧠 Heavy analysis / forecasting / research
    if heavy > 0 or research > 0:
        return "gpt-5"

    # 🔁 Safe fallback
    return "gpt-4o-mini"



# ======================================================
# OPENAI CALL (TRUE TOKEN COUNTS)
# ======================================================

def openai_with_usage(prompt: str, model: str):
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}]

    )

    usage = response.usage

    return {
        "text": response.choices[0].message.content,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens
    }

# ======================================================
# FULL PIPELINE
# ======================================================


def process_prompt(raw_prompt: str) -> Dict:
    core_words = clean_prompt(raw_prompt)
    optimized_prompt = smooth_grammar(core_words)
    model = route_model(optimized_prompt)

    # 🔹 TOKEN COUNT VIA TIKTOKEN
    original_tokens = count_tokens(raw_prompt, model)
    optimized_tokens = count_tokens(optimized_prompt, model)

    token_saved = original_tokens - optimized_tokens

    ENERGY_PER_TOKEN_KWH = 4e-7
    energy_saved_kwh = token_saved * ENERGY_PER_TOKEN_KWH

    return {
        "original_prompt": raw_prompt.strip(),
        "optimized_prompt": optimized_prompt,
        "recommended_model": model,
        "original_prompt_tokens": original_tokens,
        "optimized_prompt_tokens": optimized_tokens,
        "token_savings": token_saved,
        "reduction_percent": round(
            100 * token_saved / max(1, original_tokens),
            1
        ),
        "energy_saved_kwh": round(energy_saved_kwh, 8)
    }

# ======================================================
# TEST PROMPTS
# ======================================================

TEST_PROMPTS = [

    "Hi, Chatgpt, can you pls very much tell me what 1+1= to thank you very much chatgpt"
    ]




# ======================================================
# RUN
# ======================================================

import serial
import time

print("\n====== GPT TOKEN OPTIMIZATION & ENERGY SAVINGS ======\n")

total_saved_tokens = 0
total_energy = 0

for i, prompt in enumerate(TEST_PROMPTS, 1):

    result = process_prompt(prompt)
    percent = result["reduction_percent"]

    total_saved_tokens += result["token_savings"]
    total_energy += result["energy_saved_kwh"]

    print(f"--- Test {i} ---")
    print("Original prompt:", result["original_prompt"])
    print("Optimized prompt:", result["optimized_prompt"])
    print("Model used:", result["recommended_model"])
    print("Original tokens:", result["original_prompt_tokens"])
    print("Optimized tokens:", result["optimized_prompt_tokens"])
    print("Tokens saved:", result["token_savings"])
    print("Reduction:", f"{percent}%")
    print("Energy saved (kWh):", result["energy_saved_kwh"])
    print()

    # 🔹 OPEN SERIAL (short-lived)
    try:
        with serial.Serial("/dev/cu.usbmodem1101", 9600, timeout=1) as ser:
            time.sleep(2)  # allow Arduino to reset
            data = f"{percent}\n".encode()
            print("Sending to Arduino:", percent)
            ser.write(data)
            time.sleep(1)  # allow data transmission

    except Exception as e:
        print("Serial error:", e)

print("====== TOTAL IMPACT ======")
print("Total tokens saved:", total_saved_tokens)
print("Total energy saved (kWh):", round(total_energy, 8))
print("\nDone. Serial port released.\n")
