from speaker_local import align, suggestions

def test_alignment():
    segments=[dict(start='00:00:00',end='00:00:04',text='My name is Asha.'),dict(start='00:00:04',end='00:00:08',text='Ravi will test.'),dict(start='00:00:08',end='00:00:10',text='Unknown')]
    result=align(segments,[(0,4,'Speaker 1'),(4,8,'Speaker 2')])
    assert [s['speaker'] for s in result]==['Speaker 1','Speaker 2','Unknown']
    assert suggestions(result)=={'Speaker 1':'Asha'}

def test_conflict():
    assert suggestions([dict(speaker='S',text='My name is Asha.'),dict(speaker='S',text='My name is Priya.')])=={}


def test_token_free_mapping():
    from speaker_local import introduction_names, manual_mapping
    assert introduction_names("My name is Asha. Ravi will test.") == ["Asha"]
    segments = [dict(speaker="Unknown", start="00:00:00", end="00:00:03", text="My name is Asha."), dict(speaker="Unknown", text="Ravi will test.")]
    mapped, transcript = manual_mapping(segments, {0: "Asha"})
    assert mapped[0]["start"] == "00:00:00"
    assert mapped[1]["speaker"] == "Unknown"
    assert transcript == "Asha: My name is Asha.\n\nUnknown: Ravi will test."
