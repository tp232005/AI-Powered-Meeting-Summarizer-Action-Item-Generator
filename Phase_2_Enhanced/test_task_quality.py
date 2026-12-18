import unittest
from task_quality import vague_status_update, reviewable_task

class TaskQualityTests(unittest.TestCase):
    def test_vague_forecasts(self):
        for text in ("We Estimate It Will Be Completed By March 28.",
                     "We estimated will be completed by March 28.",
                     "We estimate it will be completed by March 28th.",
                     "It will be completed by March 28."):
            self.assertTrue(vague_status_update(text), text)

    def test_specific_work_is_kept(self):
        for text in ("Harshal will complete database testing by March 28.",
                     "We estimate database testing will be completed by March 28.",
                     "Prepare report by March 28."):
            self.assertFalse(vague_status_update(text), text)

    def test_review_protects_manual_and_completed_tasks(self):
        task = dict(mid=1,status="pending",task="It will be completed by March 28.",raw={})
        self.assertTrue(reviewable_task(task))
        self.assertFalse(reviewable_task(dict(task,status="done")))
        self.assertFalse(reviewable_task(dict(task,raw={"source":"manual"})))
        self.assertFalse(reviewable_task(dict(task,raw={"updated_at":"2026-12-18"})))
        self.assertFalse(reviewable_task(dict(task,mid=None)))

if __name__ == "__main__":
    unittest.main()
