
import streamlit as st
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
import sqlite3
import os
import uuid
import json
import tempfile

from rag import (
    initialize_rag_tables,
    load_document,
    chunk_text,
    save_document_chunks,
    calculate_file_hash,
    get_indexed_documents,
    delete_document,
    generate_rag_answer
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

st.set_page_config(
    page_title="My AI Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("My AI Assistant")
st.caption("Your personal AI assistant")

if not api_key:
    st.error("API Key belum ditemukan. Periksa file .env.")
    st.stop()

client = OpenAI(api_key=api_key)

# RAG helpers use the same SQLite database file as chat and Memory.
from rag import (
    initialize_rag_tables,
    load_document,
    chunk_text,
    calculate_file_hash,
    save_document_chunks,
    get_indexed_documents,
    delete_document,
    generate_rag_answer,
)

# Database disimpan di folder yang sama dengan app.py
DB_PATH = Path(__file__).parent / "chat_history.db"


# ==========================================
# 2. DATABASE CONNECTION
# ==========================================

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


SYSTEM_PROMPT = """
You are a professional AI Engineering Assistant.

Your responsibilities:
1. Help users understand AI and software engineering.
2. Explain technical concepts clearly.
3. Use practical examples whenever possible.
4. Explain code step by step.
5. Never invent technical information.
6. If information is insufficient, say so.

Communication rules:
- Respond in formal Indonesian by default.
- Use English for technical terminology when appropriate.
- Be concise but technically accurate.
- Prefer practical implementation over excessive theory.
"""


# ==========================================
# 3. CREATE DATABASE TABLES
# ==========================================

def initialize_database():
    with get_db_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
             CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_key TEXT NOT NULL,
                memory_value TEXT NOT NULL,
                category TEXT DEFAULT 'general',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_embeddings (
                memory_id INTEGER PRIMARY KEY,
                embedding TEXT NOT NULL,
                FOREIGN KEY (memory_id)
                    REFERENCES memories(id)
                    ON DELETE CASCADE
            )
        """)



def save_memory(key, value, category="general"):
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO memories
                (memory_key, memory_value, category)
            VALUES (?, ?, ?)
            """,
            (key, value, category)
        )


def get_memories():
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT memory_key, memory_value, category
            FROM memories
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def generate_embedding(text):
    """
    Mengubah teks menjadi numerical vector
    menggunakan OpenAI Embedding Model.
    """

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding


def save_memory_embedding(memory_id, text):

    vector = generate_embedding(text)

    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO memory_embeddings
                (memory_id, embedding)
            VALUES (?, ?)
            """,
            (
                memory_id,
                json.dumps(vector)
            )
        )


def get_memory_embeddings():

    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT
                m.id,
                m.memory_key,
                m.memory_value,
                m.category,
                e.embedding
            FROM memories m
            JOIN memory_embeddings e
                ON m.id = e.memory_id
        """).fetchall()

    results = []

    for row in rows:
        results.append({
            "id": row["id"],
            "memory_key": row["memory_key"],
            "memory_value": row["memory_value"],
            "category": row["category"],
            "embedding": json.loads(row["embedding"])
        })

    return results


def cosine_similarity(vector_a, vector_b):
    """
    Mengukur kemiripan dua vector.
    Nilai mendekati 1 berarti semakin mirip.
    """

    a = np.array(vector_a)
    b = np.array(vector_b)

    similarity = np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    return float(similarity)




def retrieve_relevant_memories(
    query,
    top_k=3,
    min_similarity=0.45
):
    memories = get_memory_embeddings()

    if not memories:
        return []

    query_vector = generate_embedding(query)

    scored_memories = []

    for memory in memories:
        similarity = cosine_similarity(
            query_vector,
            memory["embedding"]
        )

        # Hanya ambil Memory yang melewati threshold
        if similarity >= min_similarity:
            scored_memories.append({
                "memory_key": memory["memory_key"],
                "memory_value": memory["memory_value"],
                "category": memory["category"],
                "similarity": similarity
            })

    scored_memories.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    return scored_memories[:top_k]




def find_similar_memory(
    memory_text,
    duplicate_threshold=0.85,
    related_threshold=0.65,
    exclude_key=None
):
    memories = get_memory_embeddings()

    if not memories:
        return None

    new_vector = generate_embedding(memory_text)

    best_match = None
    highest_similarity = -1

    for memory in memories:
        if memory["memory_key"] == exclude_key:
            continue

        similarity = cosine_similarity(
            new_vector,
            memory["embedding"]
        )

        if similarity > highest_similarity:
            highest_similarity = similarity
            best_match = memory

    if best_match is None:
        return None

    if highest_similarity >= duplicate_threshold:
        classification = "duplicate"

    elif highest_similarity >= related_threshold:
        classification = "update_candidate"

    else:
        return None

    return {
        "memory_key": best_match["memory_key"],
        "memory_value": best_match["memory_value"],
        "similarity": highest_similarity,
        "classification": classification
    }





def delete_memory(memory_key):
    with get_db_connection() as conn:
        conn.execute(
            """
            DELETE FROM memories
            WHERE memory_key = ?
            """,
            (memory_key,)
        )





def save_or_update_memory(key, value, category="general"):

    with get_db_connection() as conn:
        existing = conn.execute(
            """
            SELECT id
            FROM memories
            WHERE memory_key = ?
            """,
            (key,)
        ).fetchone()

        if existing:
            memory_id = existing["id"]

            conn.execute(
                """
                UPDATE memories
                SET memory_value = ?, category = ?
                WHERE id = ?
                """,
                (value, category, memory_id)
            )

            result = "updated"

        else:
            duplicate = find_similar_memory(
                f"{key}: {value}"
            )

            if duplicate:
                print(
                    "Similar Memory:",
                    duplicate["memory_key"]
                )

                print(
                    "Similarity:",
                    round(duplicate["similarity"], 4)
                )

                print(
                    "Classification:",
                    duplicate["classification"]
                )

                return duplicate["classification"]

            cursor = conn.execute(
                """
                INSERT INTO memories
                    (memory_key, memory_value, category)
                VALUES (?, ?, ?)
                """,
                (key, value, category)
            )

            memory_id = cursor.lastrowid
            result = "created"

    memory_text = f"{key}: {value}"

    save_memory_embedding(
        memory_id,
        memory_text
    )

    return result




def extract_memories(user_message):

    # Ambil memory yang sudah tersimpan
    existing_memories = get_memories()

    memory_context = json.dumps(
        existing_memories,
        ensure_ascii=False,
        indent=2
    )

    prompt = f"""
    You are an intelligent memory management system.

    Analyze the user's latest message and determine
    whether it contains important long-term information.

    EXISTING USER MEMORIES:
    {memory_context}

    RULES:

    1. Extract only useful long-term information.
    2. Ignore casual conversation and temporary activities.
    3. Never extract sensitive personal information.
    4. Compare new information with existing memories.
    5. If new information updates an existing memory,
       reuse its exact memory_key.
    6. Do not create a new key for information
       that belongs to an existing memory.
    7. Create a new key only when the information
       represents a genuinely different topic.
    8. Do not overwrite existing information with
       unrelated or uncertain information.
    9. If there is nothing important, return an empty list.

    Return ONLY valid JSON:

    {{
        "memories": [
            {{
                "memory_key": "existing_or_new_key",
                "memory_value": "updated information",
                "category": "profile"
            }}
        ]
    }}

    USER MESSAGE:
    <user_message>
    {user_message}
    </user_message>
    """

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    result = json.loads(response.output_text)

    return result.get("memories", [])



# ==========================================
# 4. CONVERSATION FUNCTIONS
# ==========================================

def create_conversation():
    conversation_id = str(uuid.uuid4())

    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO conversations (id, title)
            VALUES (?, ?)
            """,
            (conversation_id, "Percakapan Baru")
        )

        conn.execute(
            """
            INSERT INTO messages (conversation_id, role, content)
            VALUES (?, ?, ?)
            """,
            (
                conversation_id,
                "system",
                SYSTEM_PROMPT
            )
        )

    return conversation_id


def get_conversations():
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT id, title, created_at
            FROM conversations
            ORDER BY created_at DESC, rowid DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_messages(conversation_id):
    with get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,)
        ).fetchall()

    return [dict(row) for row in rows]


def save_message(conversation_id, role, content):
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO messages
                (conversation_id, role, content)
            VALUES (?, ?, ?)
            """,
            (conversation_id, role, content)
        )


def update_conversation_title(conversation_id, title):
    with get_db_connection() as conn:
        conn.execute(
            """
            UPDATE conversations
            SET title = ?
            WHERE id = ?
            """,
            (title, conversation_id)
        )



def rename_conversation(conversation_id, new_title):
    with get_db_connection() as conn:
        conn.execute(
            """
            UPDATE conversations
            SET title = ?
            WHERE id = ?
            """,
            (new_title, conversation_id)
        )


def delete_conversation(conversation_id):
    with get_db_connection() as conn:
        conn.execute(
            """
            DELETE FROM conversations
            WHERE id = ?
            """,
            (conversation_id,)
        )



# ==========================================
# 5. INITIALIZE APPLICATION
# ==========================================

initialize_database()
initialize_rag_tables()

conversations = get_conversations()

# Buat conversation pertama jika database masih kosong
if not conversations:
    create_conversation()
    conversations = get_conversations()

conversation_ids = [c["id"] for c in conversations]

# Pastikan active conversation valid
if (
    "active_conversation_id" not in st.session_state
    or st.session_state.active_conversation_id not in conversation_ids
):
    st.session_state.active_conversation_id = conversation_ids[0]

def calculate_sum(a, b):
    return a + b


CALCULATOR_TOOL = {
    "type": "function",
    "name": "calculate_sum",
    "description": "Menjumlahkan dua angka. Gunakan tool ini ketika pengguna meminta penjumlahan dua angka.",
    "parameters": {
        "type": "object",
        "properties": {
            "a": {
                "type": "number",
                "description": "Angka pertama"
            },
            "b": {
                "type": "number",
                "description": "Angka kedua"
            }
        },
        "required": ["a", "b"],
        "additionalProperties": False
    },
    "strict": True
}

def execute_tool(tool_name, arguments):
    if tool_name == "calculate_sum":
        return calculate_sum(**arguments)

    raise ValueError(f"Tool tidak dikenal: {tool_name}")

execute_tool("calculate_sum", {"a": 25, "b": 17})

# ==========================================
# 6. SIDEBAR - CHAT HISTORY
# ==========================================

st.sidebar.title("Chat History")

if st.sidebar.button(
    "＋ New Conversation",
    use_container_width=True
):
    new_id = create_conversation()
    st.session_state.active_conversation_id = new_id
    st.rerun()

# Refresh daftar percakapan dari database
conversations = get_conversations()

active_id = st.sidebar.selectbox(
    "Pilih percakapan",
    options=[c["id"] for c in conversations],
    format_func=lambda cid: next(
        (c["title"] for c in conversations if c["id"] == cid),
        "Percakapan"
    ),
    key="active_conversation_id"
)

st.sidebar.divider()
st.sidebar.caption("Conversation ID")
st.sidebar.code(active_id)

st.sidebar.caption("Storage: SQLite")



# ==========================================
# AI MEMORY VIEWER & MANAGER
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("🧠 AI Memory")

memories = get_memories()

if memories:
    for memory in memories:
        memory_key = memory["memory_key"]

        with st.sidebar.expander(memory_key):

            st.caption(f"Category: {memory['category']}")

            # Form untuk mengedit memory
            edited_value = st.text_area(
                "Memory Content",
                value=memory["memory_value"],
                key=f"edit_{memory_key}"
            )

            if st.button(
                "Save Changes",
                key=f"save_{memory_key}",
                use_container_width=True
            ):
                if edited_value.strip():
                    save_or_update_memory(
                        memory_key,
                        edited_value.strip(),
                        memory["category"]
                    )

                    st.sidebar.success("Memory berhasil diperbarui!")
                    st.rerun()

            st.divider()

            if st.button(
                "Delete Memory",
                key=f"delete_{memory_key}",
                type="secondary",
                use_container_width=True
            ):
                delete_memory(memory_key)
                st.rerun()

else:
    st.sidebar.caption("Belum ada memory tersimpan.")



# ==========================================
# KNOWLEDGE BASE (RAG) MANAGER
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("📚 Knowledge Base (RAG)")
uploaded_document = st.sidebar.file_uploader(
    "Upload dokumen PDF atau TXT",
    type=["pdf", "txt"],
    key="rag_document_uploader"
)

if uploaded_document is not None:
    st.sidebar.caption(f"File: {uploaded_document.name} · {uploaded_document.size / 1024:.1f} KB")
    if st.sidebar.button("Index Document", key="rag_index_document", use_container_width=True):
        temp_path = None
        try:
            file_bytes = uploaded_document.getvalue()
            file_hash = calculate_file_hash(file_bytes)
            suffix = Path(uploaded_document.name).suffix.lower()

            # load_document works with a path; use a temporary file and always clean it up.
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(file_bytes)
                temp_path = Path(temp_file.name)

            documents = load_document(temp_path)
            # Restore the user's original filename in all chunk/source metadata.
            for document in documents:
                document["source"] = uploaded_document.name
            chunks = chunk_text(documents)
            document_id = save_document_chunks(chunks, file_hash=file_hash)
            st.sidebar.success(
                f"Dokumen berhasil diindeks (ID: {document_id}, {len(chunks)} chunks)."
            )
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Gagal mengindeks dokumen: {exc}")
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

indexed_documents = get_indexed_documents()
if indexed_documents:
    st.sidebar.caption(f"Dokumen terindeks: {len(indexed_documents)}")
    for document in indexed_documents:
        with st.sidebar.expander(
            f"{document['filename']} · {document['chunk_count']} chunks"
        ):
            st.caption(
                f"Tipe: {document['file_type']} | ID: {document['id']}"
            )
            st.caption(f"Diindeks: {document['created_at']}")
            confirm_key = f"confirm_delete_rag_{document['id']}"
            if st.checkbox("Konfirmasi hapus dokumen", key=confirm_key):
                if st.button(
                    "Hapus dokumen",
                    key=f"delete_rag_{document['id']}",
                    use_container_width=True
                ):
                    if delete_document(document["id"]):
                        st.sidebar.success("Dokumen dan seluruh chunks berhasil dihapus.")
                        st.rerun()
                    else:
                        st.sidebar.warning("Dokumen tidak ditemukan atau sudah dihapus.")
else:
    st.sidebar.caption("Belum ada dokumen terindeks.")

# Select the response mode. RAG mode intentionally bypasses Memory context.
chat_mode = st.radio(
    "Mode percakapan",
    options=["Chat biasa", "Knowledge Base (RAG)"],
    horizontal=True,
    key="chat_mode"
)
if chat_mode == "Knowledge Base (RAG)":
    st.caption("Jawaban hanya menggunakan dokumen yang sudah diindeks dan menampilkan sumbernya.")


# ==========================================
# 7. LOAD CONVERSATION MESSAGES
# ==========================================

messages = get_messages(active_id)

for message in messages:

    if message["role"] == "system":
        continue

    with st.chat_message(message["role"]):
        st.markdown(message["content"])



# ==========================================
# 8. CHAT INPUT & AI RESPONSE
# ==========================================

if prompt := st.chat_input("Tanyakan sesuatu..."):

    previous_user_messages = [
        m for m in messages if m["role"] == "user"
    ]
    if not previous_user_messages:
        update_conversation_title(active_id, prompt[:35])

    save_message(active_id, "user", prompt)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("AI sedang mencari dan menyusun jawaban..." if chat_mode == "Knowledge Base (RAG)" else "AI sedang berpikir..."):
            try:
                if chat_mode == "Knowledge Base (RAG)":
                    # Strict RAG path: no Memory extraction or Memory context is added.
                    if not get_indexed_documents():
                        rag_result = {
                            "answer": "Belum ada dokumen dalam Knowledge Base. Silakan upload dan index dokumen PDF atau TXT terlebih dahulu.",
                            "sources": [],
                            "found": False
                        }
                    else:
                        rag_result = generate_rag_answer(
                            query=prompt,
                            top_k=3,
                            min_similarity=0.3
                        )
                    answer = rag_result["answer"]
                    st.markdown(answer)

                    sources = rag_result.get("sources", [])
                    if sources:
                        with st.expander("Sumber dokumen", expanded=True):
                            for source in sources:
                                st.markdown(
                                    f"- **[{source['source_id']}] {source['filename']}** "
                                    f"— halaman {source['page']} "
                                    f"(similarity: {source['similarity']:.3f}; "
                                    f"chunk ID: {source['chunk_id']})"
                                )
                    stored_answer = answer
                    if sources:
                        source_lines = [
                            f"[{src['source_id']}] {src['filename']} — halaman {src['page']}"
                            for src in sources
                        ]
                        stored_answer += "\n\nSumber:\n" + "\n".join(source_lines)
                    save_message(active_id, "assistant", stored_answer)

                else:
                    # Existing Memory extraction/retrieval flow remains for normal chat.
                    try:
                        extracted_memories = extract_memories(prompt)
                        for memory in extracted_memories:
                            key = memory.get("memory_key")
                            value = memory.get("memory_value")
                            category = memory.get("category", "general")
                            if key and value:
                                result = save_or_update_memory(key, value, category)
                                print(f"Memory {result}: {key}")
                    except Exception as exc:
                        print(f"Memory extraction failed: {exc}")

                    all_messages = get_messages(active_id)
                    system_message = all_messages[0]
                    recent_messages = all_messages[1:][-10:]
                    updated_messages = [system_message, *recent_messages]

                    relevant_memories = retrieve_relevant_memories(prompt, top_k=3)
                    memory_context = "\n".join(
                        f"- {m['memory_key']}: {m['memory_value']}"
                        for m in relevant_memories
                    )
                    updated_messages[0]["content"] = (
                        SYSTEM_PROMPT
                        + "\n\nUser Memory:\n"
                        + (memory_context if memory_context else "Belum ada memory tersimpan.")
                    )

                    response = client.responses.create(
                        model="gpt-4.1-mini",
                        input=updated_messages,
                        tools=[CALCULATOR_TOOL]
                    )
                    
                   
                    function_calls = [
                        item
                        for item in response.output
                        if item.type == "function_call"
                    ]

                    if function_calls:
                        function_outputs = []

                        for tool_call in function_calls:
                            print("Executing Tool:", tool_call.name)

                            # Ubah arguments dari JSON string menjadi Python dictionary
                            arguments = json.loads(tool_call.arguments)

                            # Jalankan fungsi Python melalui executor
                            tool_result = execute_tool(
                                tool_call.name,
                                arguments
                            )

                            print("Tool Result:", tool_result)

                            # Siapkan hasil untuk dikirim kembali ke OpenAI
                            function_outputs.append({
                                "type": "function_call_output",
                                "call_id": tool_call.call_id,
                                "output": str(tool_result)
                            })

                        # Kirim hasil eksekusi Python kembali ke AI
                      
                        final_response = client.responses.create(
                            model="gpt-4.1-mini",
                            input=[
                                *response.output,
                                *function_outputs
                            ],
                            tools=[CALCULATOR_TOOL],
                            tool_choice="none"
                        )

                        answer = final_response.output_text

                        if not answer or not answer.strip():
                            answer = (
                                f"Perhitungan berhasil. "
                                f"Hasilnya adalah {tool_result}."
                            )


                        print("Final Response Status:", final_response.status)
                        print(
                            "Final Response Output Types:",
                            [item.type for item in final_response.output]
                        )
                        print(
                            "Final Response Text:",
                            repr(final_response.output_text)
                        )

                        answer = final_response.output_text   

                    else:
                        answer = response.output_text

                    st.markdown(answer)
                    save_message(active_id, "assistant", answer)

            except Exception as exc:
                st.error(f"Terjadi kesalahan: {exc}")


def backfill_memory_embeddings():
    memories = get_memories()
    existing_embeddings = get_memory_embeddings()

    embedded_ids = {
        memory["id"] for memory in existing_embeddings
    }

    created_count = 0

    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT id, memory_key, memory_value
            FROM memories
        """).fetchall()

    for memory in rows:
        if memory["id"] not in embedded_ids:
            memory_text = (
                f"{memory['memory_key']}: "
                f"{memory['memory_value']}"
            )

            save_memory_embedding(
                memory["id"],
                memory_text
            )

            created_count += 1

    return created_count
