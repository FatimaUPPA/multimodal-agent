# src/agent.py
import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
from src.tools import vector_search
from src.memory import get_history, add_turn

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

SYSTEM_PROMPT = """You are a multimodal AI assistant with access to a knowledge base 
of documents containing text, charts, diagrams, and tables.

When a user asks a question:
1. Decide if you need to search the knowledge base using the vector_search tool.
2. If the user shares an image directly, analyze it without needing to search.
3. Always base your answers on retrieved documents or provided images.
4. If you cannot find relevant information, say so honestly.

You reason step by step before giving your final answer (ReAct pattern)."""


def build_contents(query, history, images=None):
    contents = []
    for turn in history:
        role = "model" if turn["role"] == "assistant" else "user"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part(text=turn["content"])],
            )
        )
    current_parts = []
    if images:
        for img in images:
            current_parts.append(
                types.Part(
                    inline_data=types.Blob(
                        mime_type=img["mime_type"],
                        data=img["img_base64"],
                    )
                )
            )
            if "pdf_name" in img:
                current_parts.append(
                    types.Part(text=f"[Document: {img['pdf_name']}, Page {img['page_num']}]")
                )
    current_parts.append(types.Part(text=query))
    contents.append(types.Content(role="user", parts=current_parts))
    return contents


def run_agent(query, session_id, user_image=None):
    vector_search_tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="vector_search",
                description=(
                    "Search the document corpus to retrieve relevant pages "
                    "based on a user query. Use this when the user asks questions "
                    "about documents, reports, charts, or diagrams in the knowledge base."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="The search query to find relevant document pages",
                        )
                    },
                    required=["query"],
                ),
            )
        ]
    )

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[vector_search_tool],
        temperature=0.2,
    )

    history = get_history(session_id)
    print(f"\n  📜 Loaded {len(history)} turns from memory")

    if user_image:
        print("  🖼  User provided an image directly — analyzing...")
        contents = build_contents(query, history, images=[user_image])
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=config,
        )
        answer = response.text
        add_turn(session_id, "user", query)
        add_turn(session_id, "assistant", answer)
        return answer

    retrieved_images = []
    max_iterations = 5
    iteration = 0

    while iteration < max_iterations:
        iteration += 1
        print(f"\n  ⚙  Agent iteration {iteration}")

        contents = build_contents(query, history, images=retrieved_images or None)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=config,
        )

        tool_calls = []
        for part in response.candidates[0].content.parts:
            if part.function_call:
                tool_calls.append(part.function_call)

        if tool_calls:
            for tool_call in tool_calls:
                tool_name = tool_call.name
                tool_args = dict(tool_call.args)
                print(f"  🛠  Tool call: {tool_name}({tool_args})")
                if tool_name == "vector_search":
                    results = vector_search(tool_args["query"])
                    retrieved_images.extend(results)
            continue

        answer = response.text
        print("\n  ✅ Final answer generated")
        add_turn(session_id, "user", query)
        add_turn(session_id, "assistant", answer)
        return answer

    answer = "I was unable to find a complete answer. Please try rephrasing your question."
    add_turn(session_id, "user", query)
    add_turn(session_id, "assistant", answer)
    return answer
