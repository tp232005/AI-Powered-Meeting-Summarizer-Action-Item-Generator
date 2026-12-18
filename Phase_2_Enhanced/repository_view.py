"""Knowledge Base UI backed by the existing actor-scoped meeting store."""
import json
from datetime import date
import streamlit as st
from meeting_search import normalize
from workspace import panel_header, text, link, meta, tasks
from memory_search import retrieve

FIELDS = ['All', 'Title', 'Summary', 'Actions', 'Decisions', 'Transcript', 'Participants', 'Risks', 'Topics', 'Follow-ups', 'Recording']

def people(row):
    return sorted({str(p.get('name')) for p in json.loads(row.get('people') or '[]') if isinstance(p, dict) and p.get('name')})

def filter_rows(rows, hits=None, participant='All', status='All', start=None, end=None, media='All'):
    result = []
    for row in rows:
        when = date.fromisoformat(row['date'][:10])
        if hits is not None and row['id'] not in hits: continue
        if participant != 'All' and participant not in people(row): continue
        if status != 'All' and row['review'] != status: continue
        if start and when < start or end and when > end: continue
        if media != 'All' and (row.get('recording_type') or 'Text').casefold() != media.casefold(): continue
        result.append(row)
    return result

def render(kb, rows, llm, render_recording):
    with st.container(border=True, key='panel_kb_search'):
        panel_header('Search your meeting repository', 'Find original recordings, transcripts and structured meeting knowledge.')
        q = st.text_input('Search knowledge base', key='kb_query', placeholder='Title, person, decision, topic or phrase').strip()
        a,b,c = st.columns(3)
        field = a.selectbox('Search in', FIELDS, key='kb_field')
        participant = b.selectbox('Participant', ['All'] + sorted({p for r in rows for p in people(r)}), key='kb_person')
        status = c.selectbox('Review status', ['All'] + sorted({r['review'] for r in rows}), key='kb_status')
        a,b,c = st.columns(3)
        start = a.date_input('From', value=None, key='kb_from')
        end = b.date_input('To', value=None, key='kb_to')
        media = c.selectbox('Recording type', ['All','Text','Audio','Video'], key='kb_media')
        semantic = st.checkbox('Semantic search (all fields)', key='kb_semantic', disabled=field!='All')
        def clear():
            for k in ('query','field','person','status','from','to','media','semantic'):
                st.session_state.pop('kb_'+k,None)
        st.button('Clear filters', on_click=clear, key='kb_clear')
    if start and end and start > end:
        st.warning('From date must be before To date.'); return
    hits = None
    evidence = {}
    if q:
        hits = {r['id']:r['matched_field'] for r in kb.search(q,limit=-1,field=field)}
        if semantic and field=='All':
            try:
                matches = retrieve(kb,q,limit=max(1,len(rows)),semantic=(llm.base_url,'nomic-embed-text'))
            except Exception:
                matches = retrieve(kb,q,limit=max(1,len(rows)))
                st.caption('Embedding service unavailable; using local text similarity.')
            for m in matches:
                hits.setdefault(m['id'],'Semantic evidence')
                evidence[m['id']] = m['evidence']
    filtered = filter_rows(rows,hits,participant,status,start,end,media)
    st.caption(f'{len(filtered)} of {len(rows)} meetings')
    if not filtered:
        st.info('No matching saved meetings.'); return
    for row in filtered:
        mid = row['id']
        with st.container(border=True,key=f'panel_kb_{mid}'):
            text(row['title'],'title'); text(meta(row),'meta')
            text(' · '.join(people(row)) or 'No labeled participants','note')
            text(row.get('short_summary') or 'No summary available.')
            if hits is not None: st.caption('Matched in '+hits[mid])
            for line in evidence.get(mid,[]): text(line,'note')
            a,b,c = st.columns(3)
            with a: link('Meeting minutes','Meeting Minutes',f'kb_min{mid}',mid)
            with b: link('Tasks','Action Items',f'kb_task{mid}',mid)
            with c: link('Insights','Meeting Insights',f'kb_ins{mid}',mid)
            if st.checkbox('View stored content and recording',key=f'kb_open{mid}'):
                record = kb.get(mid)
                if not record: continue
                analysis = record['analysis']
                render_recording(record)
                if not record.get('recording_path'): st.caption('No original recording saved for this meeting.')
                transcript = analysis.get('review_transcript') or record['transcript']
                summary = analysis.get('detailed_summary') or record.get('detailed_summary') or row.get('short_summary') or ''
                st.download_button('Download transcript',transcript,f'meeting-{mid}-transcript.txt',key=f'kb_tr{mid}')
                st.download_button('Download summary',str(summary),f'meeting-{mid}-summary.txt',key=f'kb_sum{mid}')
                for name, content in [('Summary',summary),('Transcript',transcript),('Decisions',analysis.get('decisions')),('Action items',analysis.get('tasks')),('Risks',analysis.get('risks')),('Topics',analysis.get('topics')),('Follow-ups',analysis.get('follow_ups') or analysis.get('followups'))]:
                    with st.expander(name):
                        if isinstance(content,(list,dict)): st.json(content)
                        else: text(content or 'No information recorded.')
