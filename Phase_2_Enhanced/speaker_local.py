"""Optional local diarization; no audio is sent to a cloud transcription service."""
import os
import re
import tempfile
from collections import defaultdict


def seconds(value):
    if isinstance(value, (float, int)):
        return float(value)
    h, m, s = str(value).split(':')
    return int(h)*3600 + int(m)*60 + float(s)


def align(segments, turns):
    result = []
    for segment in segments:
        start, end = seconds(segment['start']), seconds(segment['end'])
        end = max(start + .01, end)
        scores = defaultdict(float)
        for a, b, label in turns:
            scores[label] += max(0, min(end,b)-max(start,a))
        ranked = sorted(scores.items(), key=lambda x:x[1], reverse=True)
        label = 'Unknown'
        if ranked and ranked[0][1] > 0 and (len(ranked)==1 or ranked[0][1] > ranked[1][1]*1.2):
            label = ranked[0][0]
        result.append(dict(segment, speaker=label))
    return result


def suggestions(segments):
    candidates = defaultdict(set)
    for seg in segments:
        if seg['speaker']=='Unknown': continue
        match = re.search(r"\b(?i:my name is|this is|i am|i'm)\s+([A-Z][a-z]+)(?:\s+([A-Z][a-z]+))?(?=\s*[,!.?]|\s+(?:and|from|here|speaking|i\b)|$)", seg['text'])
        if match:
            candidates[seg['speaker']].add(' '.join(x for x in match.groups() if x))
    return {k:next(iter(v)) for k,v in candidates.items() if len(v)==1}


def apply_local(path, metadata):
    import av
    import numpy as np
    import soundfile as sf
    import torch
    from pyannote.audio import Pipeline
    token = os.getenv('HF_TOKEN') or os.getenv('HUGGINGFACE_TOKEN')
    if not token:
        raise RuntimeError('Set HF_TOKEN and accept the community-1 model access terms on Hugging Face.')
    with tempfile.TemporaryDirectory() as folder:
        wav = os.path.join(folder,'audio.wav')
        with av.open(str(path)) as media, sf.SoundFile(wav,mode='w',samplerate=16000,channels=1,subtype='PCM_16') as out:
            resampler = av.AudioResampler(format='s16',layout='mono',rate=16000)
            for frame in media.decode(audio=0):
                for chunk in resampler.resample(frame): out.write(chunk.to_ndarray().reshape(-1))
            for chunk in resampler.resample(None): out.write(chunk.to_ndarray().reshape(-1))
        pipeline = Pipeline.from_pretrained('pyannote/speaker-diarization-community-1', token=token)
        if pipeline is None: raise RuntimeError('Model access unavailable.')
        if torch.cuda.is_available(): pipeline.to(torch.device('cuda'))
        output = pipeline(wav)
        annotation = getattr(output,'exclusive_speaker_diarization',None)
        if annotation is None: annotation = output.speaker_diarization
        labels = {}
        turns = []
        for turn, _, label in annotation.itertracks(yield_label=True):
            labels.setdefault(label, f'Speaker {len(labels)+1}')
            turns.append((turn.start,turn.end,labels[label]))
    segments = align(metadata['segments'],turns)
    if not any(s['speaker']!='Unknown' for s in segments): raise RuntimeError('No reliable speaker alignment found.')
    return dict(metadata,segments=segments,transcript='\n\n'.join(s['speaker']+': '+s['text'] for s in segments),diarization={'enabled':True,'source':'Pyannote local separation'},speaker_suggestions=suggestions(segments))


def introduction_names(text):
    """Candidates only: never infer voice identity from a mentioned name."""
    pattern = r"\b(?i:my name is|this is|i am|i'm)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)(?=\s*[,!.?]|\s+(?:and|from|here|speaking|i\b)|$)"
    return list(dict.fromkeys(re.findall(pattern, text)))


def manual_mapping(segments, assignments):
    """Preserve timestamps and leave unconfirmed segments unlabeled."""
    mapped = [dict(seg, speaker=assignments.get(i, seg.get('speaker', 'Unknown'))) for i, seg in enumerate(segments)]
    any_named = any(s['speaker'] != 'Unknown' for s in mapped)
    transcript = '\n\n'.join((s['speaker'] + ': ' if any_named else '') + s['text'] for s in mapped)
    return mapped, transcript
