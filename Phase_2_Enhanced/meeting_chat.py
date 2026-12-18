import streamlit as st
from memory_search import lookup, answer


def render(kb, llm, actor):
    st.html('''<style>.st-key-meetmind_chat_launcher {position:fixed;bottom:24px;right:24px;z-index:999; width:auto!important;} .st-key-meetmind_chat_launcher button {border-radius:24px;box-shadow:0 3px 12px #0003;}</style>''')
    history = st.session_state.setdefault('ask_meetmind_history',{}).setdefault(actor,[])
    @st.dialog('Ask MeetMind', width='large')
    def chat():
        semantic = st.checkbox('Semantic retrieval',key='ask_mm_semantic')
        if st.button('Clear chat',key='ask_mm_clear'):
            history.clear(); st.rerun(scope='fragment')
        for question,response,matches in history:
            with st.chat_message('user'): st.write(question)
            with st.chat_message('assistant'):
                st.write(response)
                for hit in matches:
                    with st.expander(f"{hit['title']} · {hit['date'][:10]}"):
                        for line in hit['evidence']: st.write(line)
        with st.form('ask_mm_form',clear_on_submit=True):
            question = st.text_input('Ask about saved meetings or tasks')
            submitted = st.form_submit_button('Send')
        if submitted and question.strip():
            with st.spinner('Searching saved meetings…'):
                matches, _ = lookup(kb,question,None,llm.base_url if semantic else None)
                history.append((question,answer(question,matches),matches)); del history[:-15]
            st.rerun(scope='fragment')
    with st.container(key='meetmind_chat_launcher'):
        if st.button('Ask MeetMind',key='ask_mm_open',type='primary'): chat()
