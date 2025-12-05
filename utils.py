def build_prompt(context_chunks,user_query):

    context_text="\n\n".join(context_chunks)

    prompt=f"""You are an AI assistant that helps people find information. Use the context provided to answer the question at the end. If the context does not contain the answer, respond with "I don't know".

Context:
{context_text}

Question: {user_query}

Answer:"""
    
    return prompt