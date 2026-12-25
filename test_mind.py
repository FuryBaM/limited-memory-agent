import unittest
from lab_v8 import Lab, Mind, EXAMPLES, TASKS, language, explore
from eval_v8 import MOVES, score


class MindTest(unittest.TestCase):
    def setUp(self):
        self.agent,self.lab = Mind(),Lab(0)
        language(self.agent)

    def test_words_without_experience(self):
        self.assertEqual(self.agent.ask(TASKS[0]).text,'Пока не знаю.')

    def test_unseen_utterances(self):
        for a,b in ((1,1),(2,0)):
            self.assertNotIn(MOVES[a][b],dict(EXAMPLES).values())
            self.assertEqual(self.agent.speak(('motor',(a,b))),MOVES[a][b])

    def test_plastic_thought(self):
        explore(self.agent,self.lab,224)
        q = TASKS[0]
        self.assertFalse(self.agent.ask(q,freeze=True).steps)
        self.assertFalse(self.agent.ask(q,horizon=2).steps)
        actual = self.agent.ask(q)
        self.assertEqual(len(actual.steps),3)
        self.assertEqual(max(v for _,v in actual.trace[1]),0.)
        self.assertGreater(max(v for _,v in actual.trace[2]),0.)
        self.assertTrue(self.lab.correct(actual,7))

    def test_query_does_not_train_on_imagination(self):
        explore(self.agent,self.lab,224)
        before = repr(vars(self.agent.memory))
        for g in range(7,15):
            ok,spoken,peak = score(self.lab,self.agent,g)
            self.assertEqual((ok,spoken),(1,1))
            self.assertLessEqual(peak,200)
        self.assertEqual(before,repr(vars(self.agent.memory)))

    def test_changed_world(self):
        explore(self.agent,self.lab,224)
        old = self.agent.ask(TASKS[0])
        self.lab.swap(7)
        self.assertEqual(self.agent.ask(TASKS[0]),old)
        explore(self.agent,self.lab,70)
        new = self.agent.ask(TASKS[0])
        self.assertNotEqual(new.text,old.text)
        self.assertEqual(new.steps[:2],old.steps[:2])
        self.assertTrue(self.lab.correct(new,7))

    def test_unknown_and_conflicting_goals(self):
        explore(self.agent,self.lab,224)
        for q in ('Куда лететь?', 'тепло или свет?'):
            self.assertEqual(self.agent.ask(q).text,'Пока не знаю.')

    def test_teach_new_word(self):
        explore(self.agent,self.lab,224)
        self.assertFalse(self.agent.ask('Обогрев?').steps)
        self.agent.label(7,'обогрев')
        self.assertEqual(self.agent.ask('Обогрев?'),self.agent.ask('тепло?'))
