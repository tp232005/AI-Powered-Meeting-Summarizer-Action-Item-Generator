"""Streamlit quality controls and safe re-analysis of a saved meeting."""
import hashlib
from datetime import datetime
import streamlit as st
import transcript_quality as tq
from speaker_local import manual_mapping

def controls(prefix):
    names=st.text_input("Names / project terms (optional)",key=prefix+"hints",help="Optional spelling hints only. Names must still be verified against the recording.")
    return dict(initial_prompt=names.strip()[:500] or None)

def draft_review(text, metadata, llm, nlp, prefix, audio=None, allow_segments=False):
    """A new draft key follows explicit edits; model output is user-reviewed only."""
    draft_key=prefix+"draft"
    if draft_key not in st.session_state: st.session_state[draft_key]=text
    with st.expander("Review and correct transcript",expanded=True):
        if audio: st.caption("Listen to the recording above before confirming names or dates.")
        mode=st.radio("Speaker mode",["Multiple / unknown","Single speaker"],horizontal=True,key=prefix+"mode")
        if mode=="Single speaker":
            name=st.text_input("Confirmed speaker name",key=prefix+"speaker")
            if st.button("Apply single speaker name",key=prefix+"applyname"):
                try:
                    if metadata.get("segments") and metadata.get("transcript")==st.session_state[draft_key]:
                        tq.single_speaker("test",name)
                        metadata["segments"], updated=manual_mapping(metadata["segments"],{i:name.strip() for i in range(len(metadata["segments"]))})
                        metadata.update(transcript=updated,diarization={"enabled":True,"source":"User-confirmed single speaker"})
                    else:
                        # Remove only transcript labels previously assigned, not ordinary sentence prefixes.
                        known={s.get("speaker") for s in metadata.get("segments",[])} | {"Unknown",name.strip()}
                        body="\n".join(line.partition(":")[2].strip() if line.partition(":")[0] in known else line for line in st.session_state[draft_key].splitlines())
                        updated=tq.single_speaker(body,name)
                    st.session_state[draft_key]=updated
                except ValueError as exc: st.warning(str(exc))
        if mode=="Multiple / unknown" and allow_segments and metadata.get("segments") and metadata.get("transcript")==st.session_state[draft_key]:
            if st.checkbox("Assign speaker names to timestamped segments",key=prefix+"map"):
                segments=metadata["segments"]
                page=st.number_input("Segment page",min_value=1,max_value=max(1,(len(segments)+19)//20),step=1,key=prefix+"segment_page")
                with st.form(prefix+"segment_form"):
                    names={}
                    for i in range((page-1)*20,min(page*20,len(segments))):
                        seg=segments[i]
                        st.write(f"{seg.get('start','')} – {seg.get('end','')} · {seg['text']}")
                        names[i]=st.text_input("Confirmed speaker (or Unknown)",seg.get("speaker","Unknown"),key=prefix+f"segment{i}")
                    apply=st.form_submit_button("Apply segment names")
                if apply:
                    try:
                        for name in names.values():
                            if name.strip()!="Unknown": tq.single_speaker("test",name)
                        mapped,updated=manual_mapping(segments,{i:name.strip() for i,name in names.items()})
                        metadata.update(segments=mapped,transcript=updated,diarization={"enabled":any(seg["speaker"]!="Unknown" for seg in mapped),"source":"Manual speaker mapping"})
                        st.session_state[draft_key]=updated
                    except ValueError as exc: st.warning(str(exc))
        if st.button("Suggest transcript corrections with Ollama",key=prefix+"ai"):
            try:
                with st.spinner("Reviewing text locally…"):
                    result=tq.proposal(llm,st.session_state[draft_key],nlp)
                if result is None: st.warning("No safe suggestion returned. Check Ollama or correct the transcript manually.")
                else: st.session_state[prefix+"proposal"]=result
            except Exception as exc: st.warning(str(exc))
        suggestion=st.session_state.get(prefix+"proposal")
        if suggestion:
            st.caption("Unverified AI suggestion. Compare with audio; names and dates must be confirmed.")
            st.code(suggestion,language=None)
            if st.button("Use suggestion as editable draft",key=prefix+"accept"):
                st.session_state[draft_key]=suggestion
                st.session_state.pop(prefix+"proposal",None)
        draft=st.text_area("Corrected transcript (editable)",key=draft_key,height=240)
        candidates=tq.participant_candidates(draft,nlp)
        st.caption("Self-introductions: "+(", ".join(candidates["introductions"]) or "None detected"))
        st.caption("People mentioned (not verified attendees): "+(", ".join(candidates["mentioned"]) or "None detected"))
    return draft

def saved(kb, meeting, transcriber, llm, get_analyzer):
    mid=meeting["id"]; old=meeting["analysis"]; root=f"quality_saved_{mid}_"
    version=hashlib.sha256(repr((meeting["transcript"],old)).encode()).hexdigest()[:12]
    prefix=root+version+"_"
    if not st.checkbox("Re-transcribe / re-analyze this saved meeting",key=prefix+"open"): return
    with st.container(border=True):
        st.caption("Use your existing recording, or correct the text. Nothing is saved until you confirm. Existing tasks and recording stay linked.")
        path=kb.get_recording_path(mid)
        if path:
            opts=controls(prefix)
            if st.button("Re-transcribe saved recording",key=prefix+"retranscribe"):
                try:
                    with st.status("Transcribing existing recording locally…",expanded=True) as status:
                        bar=status.progress(0.0,text="Opening audio…")
                        result=transcriber.transcribe_auto(str(path),progress=lambda fraction,message: bar.progress(fraction,text=message),**opts)
                    result["raw_transcript"]=result["transcript"]
                    st.session_state[prefix+"meta"]=result
                    for key in list(st.session_state):
                        if key.startswith(prefix+"segment"): st.session_state.pop(key,None)
                    st.session_state[prefix+"draft"]=result["transcript"]
                    st.session_state.pop(prefix+"analysis",None)
                    st.session_state.pop(prefix+"proposal",None)
                except Exception as exc: st.error("Transcription failed: "+str(exc))
        else: st.info("Recording unavailable. You can still correct and re-analyze the saved transcript.")
        metadata=st.session_state.setdefault(prefix+"meta",{"transcript":meeting["transcript"],"segments":old.get("transcript_segments",[]),"timing":old.get("timing"),"diarization":old.get("diarization",{}),"backend":old.get("transcription_backend")})
        if metadata.get("memory_fallback"):
            st.warning("A lighter model was used because memory was low. Review names and deadlines before saving.")
        raw=metadata.get("raw_transcript",metadata["transcript"])
        metadata.setdefault("raw_transcript",raw)
        with st.expander("Original transcript"): st.text(meeting.get("analysis",{}).get("original_transcript",meeting["transcript"]))
        analyzer=get_analyzer() if st.checkbox("Enable transcript review",key=prefix+"enable") else None
        if analyzer is None: return
        draft=draft_review(old.get("review_transcript") or meeting["transcript"],metadata,llm,analyzer.nlp,prefix,audio=bool(path),allow_segments=True)
        if st.button("Preview new analysis",key=prefix+"preview",disabled=not bool(draft.strip())):
            try:
                with st.spinner("Analyzing corrected text…"):
                    updated=tq.analysis_update(analyzer,draft,datetime.fromisoformat(meeting["date"]),old,raw,metadata)
                st.session_state[prefix+"analysis"]=(draft,updated)
            except Exception as exc: st.error(str(exc))
        preview=st.session_state.get(prefix+"analysis")
        if not preview or preview[0]!=draft: return
        revised=preview[1]
        form_prefix=prefix+hashlib.sha256(draft.encode()).hexdigest()[:10]+"_"
        st.markdown("**Preview summary**")
        st.write(revised.get("short_summary",""))
        st.write("Decisions",revised.get("decisions",[]))
        st.caption("Review extracted actions. Choose an existing action to correct it, add a new action, or skip it. All other existing tasks remain unchanged.")
        existing=old.get("tasks",[]); extracted=revised.get("tasks",[]); choices=[]
        updated_tasks=[]
        with st.form(form_prefix+"save"):
            for i,task in enumerate(extracted):
                st.write(task["task"])
                if task.get("deadline_review"): st.warning(task["deadline_review"]+": "+(", ".join(task.get("deadline_candidates",[])) or str(task.get("deadline_original",""))))
                c1,c2=st.columns(2)
                owner=c1.text_input("Assignee",value=task.get("assignee") or "Team",key=form_prefix+f"owner{i}")
                deadline=c2.text_input("Confirmed deadline (YYYY-MM-DD or blank)",value=task.get("due_date") or "",key=form_prefix+f"deadline{i}")
                options=[None,"new",*range(len(existing))]
                match=next((j for j,t in enumerate(existing) if t.get("task","").strip().casefold()==task.get("task","").strip().casefold()),None)
                choice=st.selectbox("Action to update",options,index=options.index("new" if not existing else match),format_func=lambda x:"Skip / retain existing" if x is None else "Add new task" if x=="new" else f"Update #{x+1}: {existing[x].get('task','')}",key=form_prefix+f"target{i}")
                choices.append(choice); updated_tasks.append(dict(task,assignee=owner,confirmed_deadline=deadline))
            confirm=st.checkbox("I reviewed the transcript, names, deadlines and task choices.",key=form_prefix+"confirmed")
            save=st.form_submit_button("Save corrected meeting",type="primary")
        if save:
            if not confirm: st.warning("Confirm the review before saving."); return
            try:
                for task,choice in zip(updated_tasks,choices):
                    deadline=task.pop("confirmed_deadline").strip()
                    if choice is None: continue
                    if deadline:
                        parsed=datetime.strptime(deadline,"%Y-%m-%d").date().isoformat()
                        task.update(deadline=parsed,due_date=parsed,deadline_review="")
                    else: task.update(deadline="Review required" if task.get("deadline_review") else "Not specified",due_date=None)
                new=dict(revised,tasks=tq.merge_tasks(existing,updated_tasks,choices,mid))
                analyzer.refresh_metrics(new,draft)
                if meeting.get("recording_duration"): new["stats"]["estimated_duration"]=round(meeting["recording_duration"]/60,1)
                kb.replace_reviewed_transcript(mid,meeting,draft,new)
                for key in ("history","ask_meetmind_history","saved_fingerprint"): st.session_state.pop(key,None)
                st.session_state["flash"]="Corrected meeting saved. Knowledge Base updated."
                st.rerun()
            except Exception as exc: st.error("No changes saved: "+str(exc))
