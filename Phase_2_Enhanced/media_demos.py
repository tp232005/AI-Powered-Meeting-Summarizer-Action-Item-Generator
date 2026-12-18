"""Explicitly synthetic historical examples; never overwrite real meetings."""
from datetime import datetime, timedelta
from pathlib import Path
import json
import streamlit as st
from enrichment import finalize


def render(kb, get_analyzer):
    with st.expander('Import synthetic audio/video demo meetings'):
        st.caption('Eight fictional meetings with synthesized voices and example dates. These are not real meeting recordings or evidence of live testing.')
        if not st.button('Import 8 media demos',key='import_media_demos'): return
        root = Path(__file__).parent/'samples'/'media_demos'
        manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        existing = {r['demo'] for r in kb.workspace_rows()}
        analyzer = get_analyzer()
        count = 0
        with st.spinner('Importing demo recordings and analyzing reference transcripts…'):
            for item in manifest:
                if item['key'] in existing: continue
                when = datetime.fromisoformat(item['date'])
                result = analyzer.analyze_hierarchical(item['transcript'],summary_len=5)
                if 'error' in result:
                    st.error(result['error']); return
                finalize(result,analyzer,item['transcript'],when)
                result.update(demo_key=item['key'],analysis_mode=item['type'],imported_at=datetime.now().isoformat(),transcription_backend='Synthetic reference transcript (not ASR tested)',transcript_segments=item['segments'])
                kb.save('[Demo] '+item['title'],item['transcript'],result,recording_path=str(root/item['file']),recording_name=item['file'],recording_type=item['type'],recording_duration=item['duration'])
                count += 1
        st.toast(f'Imported {count} synthetic meetings.'); st.rerun()
