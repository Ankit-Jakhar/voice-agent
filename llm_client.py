# import json
# import re
# import mlx_lm
# from mlx_lm.sample_utils import make_sampler
# from config import (
#     LLM_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE,
#     MAX_TOOL_ROUNDS
# )
# from tools import TOOLS, execute_tool

# _model = None
# _tokenizer = None


# def load_llm():
#     global _model, _tokenizer
#     print(f"Loading LLM: {LLM_MODEL}...")
#     _model, _tokenizer = mlx_lm.load(LLM_MODEL)
#     print("LLM ready!")
#     print("🔥 Warming up...")
#     _warmup()
#     print("✅ Warmup done!")


# def _warmup():
#     try:
#         prompt = _tokenizer.apply_chat_template(
#             [{"role": "user", "content": "hi"}],
#             tokenize=False,
#             add_generation_prompt=True,
#         )
#         for _ in mlx_lm.stream_generate(
#             _model, _tokenizer, prompt=prompt,
#             max_tokens=5, sampler=make_sampler(temp=0.0),
#         ):
#             break
#     except Exception:
#         pass


# def _format_messages(history: list) -> str:
#     try:
#         return _tokenizer.apply_chat_template(
#             history,
#             tokenize=False,
#             add_generation_prompt=True,
#             tools=TOOLS,
#             thinking={"type": "disabled"}
#         )
#     except Exception as e:
#         print(f"[LLM] Template error: {e}")
#         return _tokenizer.apply_chat_template(
#             history,
#             tokenize=False,
#             add_generation_prompt=True,
#         )


# def _strip_markdown(text: str) -> str:
#     """
#     Voice ke liye markdown remove karo.
#     ** bold **, * italic *, # headers, ` code `
#     """
#     text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)  # **bold** / *italic*
#     text = re.sub(r'#{1,6}\s*', '', text)                   # ## headers
#     text = re.sub(r'`([^`]*)`', r'\1', text)                # `code`
#     text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)    # [link](url)
#     text = re.sub(r'^[-*•]\s+', '', text, flags=re.MULTILINE)  # bullets
#     text = re.sub(r'\s+', ' ', text)                        # extra spaces
#     return text.strip()


# def _robust_json_parse(text: str) -> dict | None:
#     if not text or not text.strip():
#         return None
#     s = text.strip()
#     for fn in [
#         lambda x: json.loads(x),
#         lambda x: json.loads(x.replace("'", '"')),
#         lambda x: json.loads(re.sub(r',\s*([}\]])', r'\1', x)),
#         lambda x: json.loads(re.sub(r'(?<!["\w])(\w+)\s*:', r'"\1":', x)),
#     ]:
#         try:
#             return fn(s)
#         except Exception:
#             pass
#     try:
#         name = re.search(r'["\']?name["\']?\s*:\s*["\']([^"\']+)["\']', s)
#         args = re.search(r'["\']?arguments["\']?\s*:\s*(\{.*?\})', s, re.DOTALL)
#         if name:
#             result = {"name": name.group(1), "arguments": {}}
#             if args:
#                 try:
#                     result["arguments"] = json.loads(args.group(1))
#                 except Exception:
#                     pass
#             return result
#     except Exception:
#         pass
#     return None


# def _parse_tool_calls(response_text: str) -> list | None:
#     if "<tool_call>" not in response_text:
#         return None
#     try:
#         tool_calls = []
#         for part in response_text.split("<tool_call>")[1:]:
#             if "</tool_call>" not in part:
#                 continue
#             raw = part.split("</tool_call>")[0].strip()
#             parsed = _robust_json_parse(raw)
#             if parsed and parsed.get("name"):
#                 tool_calls.append(parsed)
#         return tool_calls if tool_calls else None
#     except Exception as e:
#         print(f"[TOOL] Parse error: {e}")
#         return None


# CONJUNCTIONS = {
#     'and', 'but', 'so', 'because', 'however',
#     'although', 'though', 'while', 'whereas',
#     'therefore', 'furthermore', 'moreover', 'nevertheless'
# }

# INSTANT_PHRASES = {
#     'good morning', 'good evening', 'good afternoon', 'good night',
#     'hello', 'hi there', 'hey there', 'goodbye', 'bye bye',
#     'thank you', 'thanks', 'you are welcome', 'no problem',
#     'of course', 'sure', 'absolutely', 'definitely'
# }


# def stream_response(history: list, _depth: int = 0):
#     if _model is None:
#         raise RuntimeError("LLM not loaded.")

#     if _depth > MAX_TOOL_ROUNDS:
#         yield "I'm sorry, I could not complete that request."
#         return

#     prompt = _format_messages(history)
#     print(f"[LLM] Generating depth={_depth}...")

#     full_response = ""
#     sentence_buffer = ""
#     word_count = 0
#     in_think = False
#     in_tool_call = False
#     filler_played = False
#     # ✅ think block ko fast skip karne ke liye counter
#     think_token_count = 0

#     for token_response in mlx_lm.stream_generate(
#         _model, _tokenizer,
#         prompt=prompt,
#         max_tokens=LLM_MAX_TOKENS,
#         sampler=make_sampler(temp=LLM_TEMPERATURE),
       
#     ):
#         token = token_response.text
#         full_response += token
#         sentence_buffer += token

#         # ✅ Think block handle — fast skip
#         if '<think>' in sentence_buffer:
#             in_think = True
#             think_token_count = 0

#         if in_think:
#             think_token_count += 1
#             if '</think>' in sentence_buffer:
#                 in_think = False
#                 sentence_buffer = sentence_buffer.split('</think>')[-1]
#             # think ke andar kuch yield mat karo
#             continue

#         # Tool call detect
#         if '<tool_call>' in sentence_buffer:
#             if not filler_played:
#                 yield "Let me check that for you."
#                 filler_played = True
#             in_tool_call = True

#         if '</tool_call>' in sentence_buffer:
#             in_tool_call = False
#             sentence_buffer = ""
#             continue

#         if in_tool_call:
#             continue

#         # Clean artifacts
#         sentence_buffer = sentence_buffer.replace("<|im_end|>", "")
#         word_count = len(sentence_buffer.split())

#         # Instant phrases
#         buffer_lower = sentence_buffer.strip().lower().rstrip('.,!?')
#         matched = False
#         for phrase in INSTANT_PHRASES:
#             if buffer_lower == phrase or buffer_lower.endswith(phrase):
#                 chunk = _strip_markdown(sentence_buffer.strip())
#                 if chunk:
#                     yield chunk
#                 sentence_buffer = ""
#                 word_count = 0
#                 matched = True
#                 break
#         if matched:
#             continue

#         # Punctuation split
#         for ender in ['.', '!', '?']:
#             if ender in sentence_buffer:
#                 parts = sentence_buffer.split(ender, 1)
#                 chunk = _strip_markdown(parts[0].strip() + ender)
#                 if len(chunk.split()) >= 4:
#                     yield chunk
#                 elif len(chunk.split()) >= 2:
#                     sentence_buffer = parts[0].strip() + ender + ' ' + parts[1]
#                     break
#                 sentence_buffer = parts[1]
#                 word_count = len(sentence_buffer.split())
#                 break

#         # Comma split
#         if ',' in sentence_buffer and word_count >= 5:
#             parts = sentence_buffer.split(',', 1)
#             chunk = _strip_markdown(parts[0].strip() + ',')
#             if len(chunk.split()) >= 4:
#                 yield chunk
#             sentence_buffer = parts[1]
#             word_count = len(sentence_buffer.split())
#             continue

#         # Conjunction split
#         if word_count >= 5:
#             words = sentence_buffer.strip().split()
#             for i, word in enumerate(words):
#                 if word.lower().strip('.,!?') in CONJUNCTIONS and i >= 4:
#                     chunk = _strip_markdown(' '.join(words[:i]).strip())
#                     if len(chunk.split()) >= 4:
#                         if chunk[-1] not in '.!?,':
#                             chunk += '.'
#                         yield chunk
#                     sentence_buffer = ' '.join(words[i+1:])
#                     word_count = len(sentence_buffer.split())
#                     break

#     # Remaining
#     remaining = _strip_markdown(sentence_buffer.strip().replace("<|im_end|>", ""))
#     if remaining and len(remaining.split()) >= 1 and '<tool_call>' not in remaining:
#         yield remaining

#     # Tool execution
#     tool_calls = _parse_tool_calls(full_response)
#     if not tool_calls:
#         print("[LLM] No tool calls — done")
#         return

#     print(f"[LLM] Tools: {[tc.get('name') for tc in tool_calls]}")
#     history.append({"role": "assistant", "content": full_response})

#     for tc in tool_calls:
#         name = tc.get("name", "")
#         result = execute_tool(name, json.dumps(tc.get("arguments", {})))
#         print(f"[TOOL] {name} → {result[:120]}")
#         history.append({"role": "tool", "name": name, "content": result})

#     print(f"[LLM] Follow-up depth={_depth + 1}...")
#     for chunk in stream_response(history, _depth=_depth + 1):
#         yield chunk

import json
import os
from openai import OpenAI
from config import (
    OLLAMA_API_KEY, OLLAMA_BASE_URL, OLLAMA_MODEL,
    LLM_MAX_TOKENS, LLM_TEMPERATURE,
    MAX_TOOL_ROUNDS, SYSTEM_PROMPT
)
from tools import TOOLS, execute_tool

# Ollama (OpenAI-compatible) client — ek baar banao
_client = None


def load_llm():
    """Ollama client initialize karo."""
    global _client
    # Ollama does not require a real API key; keep env override for compatibility.
    key = OLLAMA_API_KEY or os.environ.get("OLLAMA_API_KEY", "ollama")
    _client = OpenAI(api_key=key, base_url=OLLAMA_BASE_URL)
    print(f"Ollama LLM ready! Model: {OLLAMA_MODEL}")

    # Quick warmup
    print("🔥 Warming up...")
    try:
        _client.chat.completions.create(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
        )
    except Exception:
        pass
    print("✅ Warmup done!")


def _build_messages(history: list) -> list:
    """
    History ko OpenAI-compatible format mein convert karo.
    System prompt pehle add karo agar nahi hai.
    """
    messages = []

    # System prompt check
    if not history or history[0].get("role") != "system":
        messages.append({"role": "system", "content": SYSTEM_PROMPT})

    for msg in history:
        role = msg.get("role", "")

        if role == "system":
            messages.append({"role": "system", "content": msg["content"]})

        elif role == "user":
            messages.append({"role": "user", "content": msg["content"]})

        elif role == "assistant":
            # Assistant message — tool_calls bhi ho sakti hain
            m = {"role": "assistant", "content": msg.get("content", "")}
            if "tool_calls" in msg:
                m["tool_calls"] = msg["tool_calls"]
            messages.append(m)

        elif role == "tool":
            # Tool result — OpenAI-compatible tool_call_id required
            messages.append({
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id", "call_0"),
                "content": msg.get("content", "")
            })

    return messages


def _strip_markdown(text: str) -> str:
    """Voice ke liye markdown remove karo."""
    import re
    text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
    text = re.sub(r'#{1,6}\s*', '', text)
    text = re.sub(r'`([^`]*)`', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'^[-*•]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# Chunk splitting helpers
CONJUNCTIONS = {
    'and', 'but', 'so', 'because', 'however',
    'although', 'though', 'while', 'whereas',
    'therefore', 'furthermore', 'moreover', 'nevertheless'
}

INSTANT_PHRASES = {
    'good morning', 'good evening', 'good afternoon', 'good night',
    'hello', 'hi there', 'hey there', 'goodbye', 'bye bye',
    'thank you', 'thanks', 'you are welcome', 'no problem',
    'of course', 'sure', 'absolutely', 'definitely'
}


def _yield_chunks(text: str):
    """Text ko voice-sized chunks mein split karo."""
    import re
    text = _strip_markdown(text.strip())
    if not text:
        return

    # Sentence split
    sentences = re.split(r'(?<=[.!?])\s+', text)
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and len(sentence.split()) >= 2:
            yield sentence


def stream_response(history: list, _depth: int = 0):
    """
    Ollama OpenAI-compatible API se streaming response.
    Tool calls OpenAI format mein handle karta hai.
    """
    if _client is None:
        raise RuntimeError("Ollama client not loaded. Call load_llm() first.")

    if _depth > MAX_TOOL_ROUNDS:
        yield "I'm sorry, I could not complete that request."
        return

    messages = _build_messages(history)
    print(f"[LLM] Ollama generating (depth={_depth}, msgs={len(messages)})...")

    # Tools format — OpenAI compatible
    ollama_tools = []
    for t in TOOLS:
        ollama_tools.append({
            "type": "function",
            "function": {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "parameters": t["function"]["parameters"],
            }
        })

    try:
        stream = _client.chat.completions.create(
            model=OLLAMA_MODEL,
            messages=messages,
            tools=ollama_tools,
            tool_choice="auto",
            max_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
            stream=True,
        )
    except Exception as e:
        print(f"[LLM] Ollama API error: {e}")
        yield "I'm sorry, I'm having trouble connecting right now."
        return

    # Stream accumulate karo
    full_text = ""
    sentence_buffer = ""
    tool_calls_raw = {}   # index → {id, name, arguments}
    finish_reason = None
    filler_played = False

    for chunk in stream:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta is None:
            continue

        finish_reason = chunk.choices[0].finish_reason or finish_reason

        # Text content: true streaming chunks emit karo (sentence-wise)
        if delta.content:
            full_text += delta.content
            sentence_buffer += delta.content

            # Multiple sentence enders ek hi delta mein aa sakte hain.
            while True:
                end_positions = [
                    pos for pos in (
                        sentence_buffer.find("."),
                        sentence_buffer.find("!"),
                        sentence_buffer.find("?"),
                    ) if pos != -1
                ]
                if not end_positions:
                    break

                split_idx = min(end_positions)
                candidate = _strip_markdown(sentence_buffer[:split_idx + 1].strip())
                sentence_buffer = sentence_buffer[split_idx + 1:].lstrip()

                if candidate and len(candidate.split()) >= 2:
                    yield candidate

        # Tool calls accumulate
        if delta.tool_calls:
            for tc in delta.tool_calls:
                idx = tc.index
                if idx not in tool_calls_raw:
                    tool_calls_raw[idx] = {
                        "id": tc.id or f"call_{idx}",
                        "name": "",
                        "arguments": ""
                    }
                    # Filler — tool call shuru hote hi
                    if not filler_played:
                        yield "Let me check that for you."
                        filler_played = True

                if tc.function:
                    if tc.function.name:
                        tool_calls_raw[idx]["name"] += tc.function.name
                    if tc.function.arguments:
                        tool_calls_raw[idx]["arguments"] += tc.function.arguments

    print(f"[LLM] Done | finish={finish_reason} | text={len(full_text)} | tools={len(tool_calls_raw)}")

    # Stream ke end par bacha hua tail text flush karo
    remaining = _strip_markdown(sentence_buffer.strip())
    if remaining and len(remaining.split()) >= 1:
        yield remaining

    # Tool calls nahi hain toh done
    if not tool_calls_raw:
        return

    # ── Tool execution ─────────────────────────────────────────
    tool_calls_list = []
    for idx in sorted(tool_calls_raw.keys()):
        tc = tool_calls_raw[idx]
        tool_calls_list.append({
            "id": tc["id"],
            "type": "function",
            "function": {
                "name": tc["name"],
                "arguments": tc["arguments"]
            }
        })

    print(f"[LLM] Tools: {[tc['function']['name'] for tc in tool_calls_list]}")

    # Assistant message with tool_calls
    history.append({
        "role": "assistant",
        "content": full_text,
        "tool_calls": tool_calls_list
    })

    # Execute each tool
    for tc in tool_calls_list:
        name = tc["function"]["name"]
        try:
            args = json.loads(tc["function"]["arguments"])
        except Exception:
            args = {}

        result = execute_tool(name, json.dumps(args))
        print(f"[TOOL] {name} → {result[:120]}")

        history.append({
            "role": "tool",
            "tool_call_id": tc["id"],
            "name": name,
            "content": result
        })

    # Follow-up generation
    print(f"[LLM] Follow-up depth={_depth + 1}...")
    for chunk in stream_response(history, _depth=_depth + 1):
        yield chunk