
import streamlit as st
import sqlite3
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datetime import datetime

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="EduAI | Teacher Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DB_NAME = "school.db"

# ---------------- DATABASE ----------------

def get_db():
    return sqlite3.connect(DB_NAME, check_same_thread=False)

def init_db():
    with get_db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            class_name TEXT NOT NULL,
            email TEXT DEFAULT '',
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS lessons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            subject TEXT,
            class_name TEXT,
            description TEXT,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS grades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER,
            subject TEXT,
            grade REAL,
            date TEXT,
            FOREIGN KEY(student_id) REFERENCES students(id)
        );

        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            description TEXT,
            due_date TEXT,
            completed INTEGER DEFAULT 0
        );
        """)

init_db()

# ---------------- AI MODEL ----------------

@st.cache_resource(show_spinner=False)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    model.eval()
    return tokenizer, model

def ask_ai(question, history=None, system_prompt=None):
    tokenizer, model = load_model()

    messages = [
        {
            "role": "system",
            "content": system_prompt or
            "Ти си EduAI, професионален образователен асистент. "
            "Отговаряй на български език, ясно, точно и структурирано. "
            "Помагай на учители с уроци, тестове и образователни материали."
        }
    ]

    if history:
        messages.extend(history[-8:])

    messages.append({"role": "user", "content": question})

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=450,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)

# ---------------- UI DESIGN ----------------


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f7fc;
}

.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}

section[data-testid="stSidebar"] {
    background: #101a30;
    border-right: 1px solid #25334e;
}

section[data-testid="stSidebar"] * {
    color: #e8efff !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 9px 12px;
    border-radius: 9px;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #243653;
}

.hero {
    background: linear-gradient(120deg, #142c50, #2869c9);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 10px 30px rgba(20,50,100,.12);
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 800;
}

.hero p {
    color: #dceaff;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #e6ebf3;
    box-shadow: 0 4px 15px rgba(0,0,0,.03);
}

.stButton > button {
    border-radius: 11px;
    border: none;
    background: #2869c9;
    color: white;
    font-weight: 600;
    padding: 12px 18px;
    transition: .2s;
}

.stButton > button:hover {
    background: #174e9e;
    color: white;
    transform: translateY(-2px);
}

.stTextInput input, .stTextArea textarea,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 10px;
}

h1, h2, h3 {
    color: #172b4d;
    font-weight: 750;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

hr {
    border-color: #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------


# ---------------- SIDEBAR ----------------

def navigate_to(destination):
    st.session_state["navigation"] = destination

st.session_state.setdefault("navigation", "Начало")

with st.sidebar:
    st.markdown("# 🎓 EduAI")
    st.caption("YOUR DIGITAL TEACHER ASSISTANT")

    st.divider()

    st.markdown("### ОСНОВНО")

    page = st.radio(
        "Навигация",
        [
            "Начало",
            "AI Chatbot",
            "Генератор на уроци",
            "Генератор на тестове",
            "Ученици",
            "Оценки",
            "Уроци",
            "Задачи",
            "Статистика"
        ],
        key="navigation",
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### SYSTEM")
    st.caption("🟢 Системата е активна")
    st.caption("EduAI Platform v2.0")

# ---------------- DATA HELPERS ----------------

def read_table(query, params=()):
    with get_db() as conn:
        return pd.read_sql_query(query, conn, params=params)

def execute(query, params=()):
    with get_db() as conn:
        conn.execute(query, params)

students = read_table("SELECT * FROM students")
lessons = read_table("SELECT * FROM lessons")
grades = read_table("""
    SELECT grades.*, students.name AS student_name
    FROM grades
    LEFT JOIN students ON grades.student_id = students.id
""")
tasks = read_table("SELECT * FROM tasks")

# ---------------- HOME ----------------

if page == "Начало":

    st.markdown("""
    <div class="hero">
        <h1>Добре дошли в EduAI 👋</h1>
        <p>Вашият интелигентен помощник за по-добро образование.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Ученици", len(students))
    c2.metric("Уроци", len(lessons))
    c3.metric("Оценки", len(grades))
    c4.metric("Задачи", len(tasks))

    st.subheader("🚀 Бърз достъп")

    a, b, c = st.columns(3)

    with a:
        if st.button("🤖 Отвори AI Chatbot", use_container_width=True):
            st.session_state["page"] = "AI Chatbot"
            st.rerun()

    with b:
        if st.button("📚 Създай урок", use_container_width=True):
            st.session_state["page"] = "Генератор на уроци"
            st.rerun()

    with c:
        if st.button("👨‍🎓 Добави ученик", use_container_width=True):
            st.session_state["page"] = "Ученици"
            st.rerun()

    st.subheader("📋 Последни ученици")
    st.dataframe(
        students.tail(5),
        use_container_width=True,
        hide_index=True
    )

# ---------------- CHATBOT ----------------

elif page == "AI Chatbot":

    st.title("🤖 EduAI Chatbot")
    st.caption("Вашият AI асистент за образование.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    col1, col2 = st.columns([4, 1])

    with col2:
        if st.button("🗑️ Изчисти чата"):
            st.session_state.messages = []
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Попитайте EduAI нещо...")

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("EduAI мисли..."):
                try:
                    answer = ask_ai(
                        question,
                        st.session_state.messages[:-1]
                    )
                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })
                except Exception as e:
                    st.error(f"Грешка при зареждане на AI: {e}")

# ---------------- LESSON GENERATOR ----------------

elif page == "Генератор на уроци":

    st.title("📚 AI Генератор на уроци")
    st.write("Създавайте образователни планове с помощта на AI.")

    with st.form("lesson_generator"):
        subject = st.selectbox(
            "Предмет",
            ["Математика", "История", "Български език",
             "Английски език", "Информатика", "Биология",
             "Физика", "География", "Химия", "Друг"]
        )

        topic = st.text_input("Тема на урока")
        grade_class = st.selectbox(
            "Клас",
            [str(i) + " клас" for i in range(1, 13)]
        )
        duration = st.selectbox(
            "Продължителност",
            ["40 минути", "45 минути", "80 минути"]
        )

        submitted = st.form_submit_button(
            "✨ Генерирай урок",
            use_container_width=True
        )

    if submitted and topic:
        prompt = f"""
        Създай подробен план на урок по {subject}.
        Тема: {topic}.
        Клас: {grade_class}.
        Продължителност: {duration}.

        Включи:
        1. Цели на урока.
        2. Необходими материали.
        3. Въведение.
        4. Основна част.
        5. Практически задачи.
        6. Обобщение.
        7. Домашна работа.
        """

        try:
            with st.spinner("Създавам урока..."):
                result = ask_ai(prompt)
            st.markdown("### 📖 Генериран урок")
            st.markdown(result)

            if st.button("💾 Запази генерирания урок"):
                execute(
                    """INSERT INTO lessons
                    (title, subject, class_name, description, created_at)
                    VALUES (?, ?, ?, ?, ?)""",
                    (topic, subject, grade_class, result,
                     datetime.now().strftime("%Y-%m-%d"))
                )
                st.success("Урокът е запазен!")
                st.rerun()

        except Exception as e:
            st.error(f"AI грешка: {e}")

# ---------------- TEST GENERATOR ----------------

elif page == "Генератор на тестове":

    st.title("📝 Генератор на тестове")

    subject = st.selectbox(
        "Предмет",
        ["Математика", "История", "Български език",
         "Английски език", "Информатика", "Биология"]
    )

    topic = st.text_input("Тема на теста")
    class_name = st.selectbox(
        "Клас",
        [f"{i} клас" for i in range(1, 13)]
    )
    number = st.slider("Брой въпроси", 5, 20, 10)
    test_type = st.selectbox(
        "Тип",
        ["Избираем отговор", "Отворени въпроси", "Смесен тест"]
    )

    if st.button("✨ Създай тест", use_container_width=True):
        if topic:
            prompt = f"""
            Създай тест по {subject}, тема {topic},
            за {class_name}, с {number} въпроса.
            Тип: {test_type}.
            Дай ясни въпроси, възможни отговори и отделен
            раздел с верните отговори.
            """
            try:
                with st.spinner("Генерирам тест..."):
                    test = ask_ai(prompt)
                st.markdown("### Резултат")
                st.markdown(test)
            except Exception as e:
                st.error(f"Грешка: {e}")

# ---------------- STUDENTS ----------------

elif page == "Ученици":

    st.title("👨‍🎓 Управление на ученици")

    with st.expander("➕ Добави нов ученик", expanded=False):
        with st.form("student_form"):
            name = st.text_input("Име и фамилия")
            class_name = st.text_input("Клас")
            email = st.text_input("Имейл (незадължително)")

            if st.form_submit_button("Добави ученик"):
                if name.strip() and class_name.strip():
                    execute(
                        """INSERT INTO students
                        (name, class_name, email, created_at)
                        VALUES (?, ?, ?, ?)""",
                        (name.strip(), class_name.strip(), email.strip(),
                         datetime.now().strftime("%Y-%m-%d"))
                    )
                    st.success("Ученикът е добавен!")
                    st.rerun()
                else:
                    st.warning("Попълнете име и клас.")

    search = st.text_input("🔍 Търси ученик")

    filtered = students.copy()

    if search:
        filtered = filtered[
            filtered["name"].str.contains(search, case=False, na=False)
        ]

    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.subheader("Изтриване на ученик")

    if not students.empty:
        selected = st.selectbox(
            "Избери ученик",
            students["id"],
            format_func=lambda x: students.loc[
                students["id"] == x, "name"
            ].iloc[0]
        )

        if st.button("🗑️ Изтрий ученик"):
            execute("DELETE FROM grades WHERE student_id=?", (int(selected),))
            execute("DELETE FROM students WHERE id=?", (int(selected),))
            st.success("Ученикът е изтрит.")
            st.rerun()

# ---------------- GRADES ----------------

elif page == "Оценки":

    st.title("📊 Управление на оценки")

    if students.empty:
        st.info("Първо добавете ученици.")
    else:
        with st.form("grade_form"):
            student_id = st.selectbox(
                "Ученик",
                students["id"],
                format_func=lambda x: students.loc[
                    students["id"] == x, "name"
                ].iloc[0]
            )

            subject = st.text_input("Предмет")
            grade = st.selectbox(
                "Оценка",
                [2, 3, 4, 5, 6]
            )

            if st.form_submit_button("Запази оценка"):
                if subject.strip():
                    execute(
                        """INSERT INTO grades
                        (student_id, subject, grade, date)
                        VALUES (?, ?, ?, ?)""",
                        (int(student_id), subject.strip(), grade,
                         datetime.now().strftime("%Y-%m-%d"))
                    )
                    st.success("Оценката е записана!")
                    st.rerun()
                else:
                    st.warning("Въведете предмет.")

    st.subheader("Всички оценки")
    st.dataframe(grades, use_container_width=True, hide_index=True)

    if not grades.empty:
        csv = grades.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Изтегли оценките (CSV)",
            csv,
            "grades.csv",
            "text/csv"
        )

# ---------------- LESSONS ----------------

elif page == "Уроци":

    st.title("📚 Библиотека с уроци")

    if lessons.empty:
        st.info("Все още няма записани уроци.")
    else:
        for _, lesson in lessons.iterrows():
            with st.expander(
                f"📖 {lesson['title']} | {lesson['subject']}"
            ):
                st.write("Клас:", lesson["class_name"])
                st.markdown(lesson["description"])
                if st.button(
                    "Изтрий урок",
                    key=f"delete_lesson_{lesson['id']}"
                ):
                    execute(
                        "DELETE FROM lessons WHERE id=?",
                        (int(lesson["id"]),)
                    )
                    st.rerun()

# ---------------- TASKS ----------------

elif page == "Задачи":

    st.title("📅 Задачи и организация")

    with st.form("task_form"):
        title = st.text_input("Заглавие")
        description = st.text_area("Описание")
        due_date = st.date_input("Краен срок")

        if st.form_submit_button("Добави задача"):
            if title.strip():
                execute(
                    """INSERT INTO tasks
                    (title, description, due_date)
                    VALUES (?, ?, ?)""",
                    (title, description, str(due_date))
                )
                st.success("Задачата е добавена!")
                st.rerun()

    st.subheader("Моите задачи")

    for _, task in tasks.iterrows():
        col1, col2 = st.columns([5, 1])

        with col1:
            done = st.checkbox(
                f"{task['title']} – {task['due_date']}",
                value=bool(task["completed"]),
                key=f"task_{task['id']}"
            )
            if done != bool(task["completed"]):
                execute(
                    "UPDATE tasks SET completed=? WHERE id=?",
                    (int(done), int(task["id"]))
                )
                st.rerun()

            st.caption(task["description"])

        with col2:
            if st.button("🗑️", key=f"del_task_{task['id']}"):
                execute(
                    "DELETE FROM tasks WHERE id=?",
                    (int(task["id"]),)
                )
                st.rerun()

# ---------------- STATISTICS ----------------

elif page == "Статистика":

    st.title("📈 Статистика и анализ")

    c1, c2, c3 = st.columns(3)

    c1.metric("Ученици", len(students))
    c2.metric("Общо оценки", len(grades))
    c3.metric("Записани уроци", len(lessons))

    if not grades.empty:
        st.subheader("Среден успех по предмет")

        subject_avg = grades.groupby("subject")["grade"].mean()
        st.bar_chart(subject_avg)

        st.subheader("Среден успех на учениците")

        student_avg = grades.groupby("student_name")["grade"].mean()
        st.bar_chart(student_avg)

        st.dataframe(
            student_avg.reset_index(name="Среден успех"),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Добавете оценки, за да видите статистиката.")

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center><small>EduAI Teacher Assistant • "
    "Built with Python & Streamlit</small></center>",
    unsafe_allow_html=True
)
