def build_prompt(context_chunks, user_query):
    context_text = "\n\n".join(context_chunks)

    prompt = f"""
You are an AI assistant that helps people find information.
Use the context to answer the question. If not found, say "I don't know".

Context:
{context_text}

Question: {user_query}

Answer:
"""
    return prompt

if __name__ == "__main__":
    print(build_prompt(["hello world"], "what is this?"))
