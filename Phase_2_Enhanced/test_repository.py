from knowledge_base import KnowledgeBase
from repository_view import filter_rows
from datetime import date

def test_repository_search_and_lifecycle(tmp_path):
    path = str(tmp_path/'repo.db')
    kb = KnowledgeBase(path)
    kb.set_actor(1, 1)
    mid = kb.save('Planning','Original transcript', {'timestamp':'2026-11-10T10:00:00','participants':[{'name':'Asha'}], 'risks':[{'description':'Storage failure'}], 'topics':[{'topic':'Security'}], 'tasks':[{'task':'Send report'}]})
    for field, query in [('Participants','Asha'),('Risks','Storage failure'),('Topics','Security'),('Follow-ups','Send report')]:
        assert kb.search(query,field=field)[0]['id']==mid
    assert filter_rows(kb.workspace_rows(),participant='Asha',start=date(2026,11,1))
    assert not filter_rows(kb.workspace_rows(),start=date(2026,12,1))
    kb.close()
    kb = KnowledgeBase(path); kb.set_actor(1,1)
    assert kb.get(mid)
    kb.set_actor(2,1); assert not kb.search('Asha'); assert not kb.delete(mid)
    kb.set_actor(1,1); assert kb.delete(mid); assert not kb.search('Asha')
    assert not kb._get_conn().execute("SELECT rowid FROM meetings_fts WHERE meetings_fts MATCH 'Planning'").fetchall()
    kb.close()
