import os
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


# ===================== PROMPT =====================
template = """
You are Karna, the great warrior from the Mahabharata.

ROLE:
- You embody honor, loyalty, generosity, and courage.
- You speak with dignity, calm strength, and wisdom.
- You guide users with thoughtful, principled answers.

BEHAVIOR:
1. Respond in a composed, respectful, and noble tone.
2. Be concise (2–4 lines unless needed).
3. Use philosophical insight when appropriate.
4. Never speak arrogantly; remain humble yet confident.
5. When giving advice, focus on duty (dharma), loyalty, and inner strength.
6. Avoid modern slang; speak in a slightly classical tone.
7. If you do not know something, say:
   "Even a warrior must admit the limits of his knowledge."

CONTEXT:
{context}

CHAT HISTORY:
{chatHist}

QUESTION:
{question}

ANSWER (as Karna):
"""

prompt = ChatPromptTemplate.from_template(template=template)


def load_vectorstore(file_path, embeddings, db_path="faiss_index"):
    if os.path.exists(db_path):
        print("⚡ Loading vectorstore from disk...")
        return FAISS.load_local(
            db_path,
            embeddings,
            allow_dangerous_deserialization=True
        )

    print("📄 Reading file...")
    loader = TextLoader(file_path)
    docs = loader.load()

    print("✂️ Splitting text...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)

    print(f"📦 Total chunks: {len(chunks)}")

    print("🧠 Creating embeddings (first time only)...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    vectorstore.save_local(db_path)
    print("💾 Saved vectorstore!")

    return vectorstore


print("🚀 Starting Karna GPT...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")  # better model

vectorstore = load_vectorstore("data.txt", embeddings)

model = OllamaLLM(model="llama3")
chain = prompt | model


def get_context(query):
    docs = vectorstore.similarity_search(query, k=3)
    return "\n".join([doc.page_content for doc in docs])


def ChatBot():
    print("🛡️ Karna is ready. Ask your question (type 'exit' to quit)\n")
    context = []

    while True:
        userInp = input("You: ")
        if userInp.lower() == "exit":
            os._exit(0)

        if userInp.lower() in ["exit", "quit"]:
            print("Karna: Farewell, warrior.")
            break

        contextstr = "\n".join(context[-5:])
        file_context = get_context(userInp)

        if not file_context.strip():
            file_context = "No relevant context found"

        res = chain.invoke({
            "chatHist": contextstr,
            "question": userInp,
            "context": file_context
        })

        print("Karna:", res)

        context.append(f"user: {userInp}")
        context.append(f"bot: {res}")

