from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from associative_memory.cupmem_adapter import ask_saved_conversation
from associative_memory.embedding import LexicalEncoder
from associative_memory.live_memory import LiveMemory
from associative_memory.local_model import LocalModelError


class LiveMemoryTests(unittest.TestCase):
    def test_atomic_capture_is_persistent_idempotent_and_time_scoped(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'memory.sqlite'
            with LiveMemory(path) as memory:
                first = memory.capture_facts('user','first','I live in Porto. My bike is blue.',
                                             extract=lambda _: '{"facts":[["user residence","Porto"]]}')
                second = memory.capture_facts('user','second','I now live in Lisbon.',
                                              extract=lambda _: '{"facts":[["user residence","Lisbon"]]}')
                unused = Mock(side_effect=AssertionError('the stored write should be reused'))
                self.assertEqual(memory.capture_facts('user','second','I now live in Lisbon.',extract=unused),second)
                unused.assert_not_called()
                self.assertEqual(first['fact_count'],1)
                self.assertEqual(second['fact_count'],1)
            with LiveMemory(path) as memory:
                older = memory.recall_facts('user','Where do I live?',as_of=first['sequence'],linked=True)
                current = memory.recall_facts('user','Where do I live?',linked=True)
                self.assertEqual(older['source_ids'],['first'])
                self.assertNotIn('Lisbon',older['context'])
                fused = memory.recall_facts('user','Where do I live?',as_of=first['sequence'],view='fusion')
                self.assertEqual(fused['source_ids'],['first'])
                self.assertIn('My bike is blue.',fused['context'])
                self.assertEqual(current['source_ids'],['first','second'])
                memory.mark('user','review','second','Lisbon')
                self.assertNotIn('Lisbon',memory.recall_facts('user','Where do I live?')['context'])
                self.assertEqual(memory.turns('user')[1]['content'],'I now live in Lisbon.')

    def test_cupmem_uses_original_user_messages_visible_at_the_requested_turn(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'memory.sqlite'
            with LiveMemory(path) as memory:
                memory.append('team', 'first', 'I live in Porto.')
                memory.mark('team', 'review', 'first', 'Porto')
                cutoff = memory.append('team', 'second', 'I moved to Lisbon.')
                memory.append('team', 'later', 'I now live in Braga.')
                memory.append('other', 'unrelated', 'I live in Madrid.')
            engine = Mock()
            result = ask_saved_conversation(engine, path, 'team', ['Where do I live?'], as_of=cutoff)
            written = [call.kwargs['session'][0]['content'] for call in engine.write_session.call_args_list]
            self.assertEqual(written, ['I live in Porto.', 'I moved to Lisbon.'])
            self.assertEqual(result['source_ids'], ['first', 'second'])
            engine.answer_query.assert_called_once_with(query_label='q1', query_text='Where do I live?')

    def test_receiving_a_possible_correction_keeps_both_sources_and_expands_recall(self):
        original = 'Atlas launches Friday. Lin coordinates Atlas.'
        received = 'Move it to Monday.'
        encoder = LexicalEncoder([original, received, 'Orion launches Friday.'])
        with LiveMemory(':memory:') as memory:
            before = memory.append('team', 'atlas', original)
            memory.append('team', 'orion', 'Orion launches Friday.')

            def judge(candidates, message):
                self.assertEqual(message, received)
                self.assertIn('atlas', {row['turn_id'] for row in candidates})
                return '{"target":"atlas","old":"Friday","new":"Monday"}'

            outcome = memory.receive('team', 'change', received, encoder=encoder, judge=judge)
            self.assertEqual(outcome['status'], 'linked')
            self.assertIsNone(outcome['replaces'])
            self.assertEqual(outcome['possible_change'], dict(target='atlas', old='Friday', new='Monday'))
            row = memory.turns('team')[-1]
            self.assertEqual(row['content'], received)
            self.assertEqual(memory.turns('team')[0]['content'], original)
            self.assertEqual(memory.recall('team', 'Atlas', follow_possible=False)['source_ids'], ['atlas'])
            self.assertEqual(memory.recall('team', 'Atlas')['source_ids'], ['atlas', 'change'])
            self.assertEqual(memory.recall('team', 'Monday')['source_ids'], ['atlas', 'change'])
            self.assertEqual(memory.recall('team', 'Atlas', possible_rank_limit=1)['source_ids'], ['atlas'])
            self.assertEqual(memory.recall('team', 'Atlas', as_of=before)['source_ids'], ['atlas'])
            self.assertEqual(memory.recall('team', 'Atlas', limit=1)['source_ids'], ['atlas'])

            def must_not_run(*args):
                self.fail('An identical retry must reuse the previous decision')

            self.assertEqual(memory.receive('team', 'change', received, encoder=encoder, judge=must_not_run), outcome)
            with self.assertRaisesRegex(ValueError, 'different contents'):
                memory.receive('team', 'change', 'Make it Tuesday', encoder=encoder, judge=must_not_run)

    def test_external_candidates_cannot_review_an_unseen_turn(self):
        with LiveMemory(':memory:') as memory:
            memory.append('team', 'original', 'Atlas launches Friday.')
            memory.append('other', 'outside', 'Atlas launches Friday.')
            judge = Mock(return_value='{"target":"original","old":"Friday","new":"Monday"}')
            with self.assertRaisesRegex(ValueError, 'active turns'):
                memory.receive('team', 'change', 'Atlas launches Monday.', candidate_ids=['outside'], judge=judge)
            judge.assert_not_called()
            received = memory.receive('team', 'change', 'Atlas launches Monday.',
                                      candidate_ids=['original'], judge=judge)
            self.assertEqual(received['possible_change']['target'], 'original')
            self.assertEqual(memory.turns('team')[0]['content'], 'Atlas launches Friday.')
            self.assertEqual([row['turn_id'] for row in judge.call_args.args[0]], ['original'])
            judge.reset_mock()
            detached = memory.receive('team', 'note', 'I will write a note.', candidate_ids=[], judge=judge)
            self.assertEqual(detached['status'], 'appended')
            judge.assert_not_called()

    def test_receive_retains_unverified_or_model_unavailable_messages(self):
        original = 'The limit is 15.'
        msg = 'The new limit is 18.'
        encoder = LexicalEncoder([original, msg])
        with LiveMemory(':memory:') as memory:
            memory.append('team', 'first', original)
            for n, raw in enumerate(('{"target":"first","old":"40","new":"18"}',
                                      '{"target":"first","old":"15","new":"20"}',
                                      '{"target":"another-conversation","old":"15","new":"18"}')):
                outcome = memory.receive('team', str(n), msg, encoder=encoder, judge=lambda *_: raw)
                self.assertEqual(outcome['status'], 'invalid_match')
                self.assertIsNone(outcome['replaces'])
                self.assertEqual(memory.turns('team')[-1]['content'], msg)
            with patch('associative_memory.model_cache.ModelCache', side_effect=LocalModelError('offline')):
                saved = memory.receive('team', 'offline', msg)
            self.assertEqual(saved['status'], 'matcher_unavailable')
            self.assertEqual(memory.turns('team')[-1]['content'], msg)

    def test_receive_does_not_apply_a_decision_to_a_concurrently_changed_history(self):
        old, new = 'Atlas launches Friday.', 'The Atlas release moves to Monday.'
        with TemporaryDirectory() as root, LiveMemory(Path(root) / 'memory.sqlite') as memory:
            memory.append('team', 'old', old)

            def judge(candidates, message):
                with LiveMemory(Path(root) / 'memory.sqlite') as other:
                    other.append('team', 'concurrent', 'Atlas launches Tuesday.', replaces='old')
                return '{"target":"old","old":"Friday","new":"Monday"}'

            outcome = memory.receive('team', 'received', new, encoder=LexicalEncoder([old,new]), judge=judge)
            self.assertEqual(outcome['status'], 'stale_candidates')
            self.assertIsNone(outcome['replaces'])
            self.assertEqual(memory.turns('team')[-1]['content'], new)

    def test_even_an_incorrect_possible_link_preserves_the_raw_messages(self):
        old, competing = 'Atlas launches Friday.', 'Orion launches Friday.'
        for message in ('Move the launch to Monday.', 'Atlas launches Monday. Lin sends the slides.'):
            with self.subTest(message=message), LiveMemory(':memory:') as memory:
                memory.append('team', 'atlas', old)
                memory.append('team', 'orion', competing)
                encoder = LexicalEncoder([old, competing, message])
                judge = lambda *_: '{"target":"atlas","old":"Friday","new":"Monday"}'
                outcome = memory.receive('team', 'new', message, encoder=encoder, judge=judge)
                self.assertEqual(outcome['status'], 'linked')
                self.assertIsNone(outcome['replaces'])
                self.assertEqual([row['content'] for row in memory.turns('team')], [old, competing, message])

    def test_correction_keeps_history_and_respects_query_time(self):
        with LiveMemory(':memory:') as memory:
            first = memory.append('team', 'old', 'Atlas launches on Friday.', topic='Atlas launch')
            before = memory.recall('team', 'When does Atlas launch?')
            memory.append('team', 'revised', 'Move it to Monday.', replaces='old')
            after = memory.recall('team', 'When does Atlas launch?')
            self.assertEqual(after['source_ids'], ['revised'])
            self.assertIn('Atlas launch', after['context'])
            self.assertEqual(memory.recall('team', 'When does Atlas launch?', as_of=first), before)
            self.assertEqual(memory.recall('team', 'When does Atlas launch?', view='history')['source_ids'],
                             ['old', 'revised'])

    def test_retry_and_stale_correction_are_atomic(self):
        with TemporaryDirectory() as root:
            db = Path(root) / 'memory.sqlite'
            with LiveMemory(db) as memory:
                memory.append('team', 'v1', 'Meeting Monday.', topic='meeting')
                second = memory.append('team', 'v2', 'Meeting Tuesday.', replaces='v1')
                memory.append('team', 'v3', 'Meeting Wednesday.', replaces='v2')
            with LiveMemory(db) as memory:
                self.assertEqual(memory.append('team', 'v2', 'Meeting Tuesday.', replaces='v1'), second)
                with self.assertRaisesRegex(ValueError, 'different contents'):
                    memory.append('team', 'v2', 'A different meeting.', replaces='v1')
                with self.assertRaisesRegex(ValueError, 'newer version'):
                    memory.append('team', 'old-fork', 'Meeting Thursday.', replaces='v1')
                with self.assertRaisesRegex(ValueError, 'absent'):
                    memory.append('other', 'guess', 'Meeting today.', replaces='v3')
                self.assertEqual([r['turn_id'] for r in memory.turns('team')], ['v1', 'v2', 'v3'])
                self.assertEqual(memory.turns('other'), [])

    def test_recall_cannot_leak_future_turns_or_overflow_budget(self):
        with LiveMemory(':memory:') as memory:
            first = memory.append('team', 'first', 'Meeting Monday.')
            memory.append('team', 'future', 'Meeting next month.', replaces='first')
            for view in ('current', 'history'):
                self.assertEqual(memory.recall('team', 'meeting', view=view, as_of=first)['source_ids'], ['first'])
            self.assertEqual(memory.recall('team', 'meeting', budget_bytes=1)['source_ids'], [])

    def test_correction_suggestions_are_read_only_and_leave_hypotheticals_alone(self):
        with LiveMemory(':memory:') as memory:
            memory.append('team', 'owner', 'Maya leads Atlas.', topic='Atlas owner')
            memory.append('team', 'launch', 'Atlas launches Friday.', topic='Atlas launch date')
            proposal = memory.suggest_replacement('team', 'Correction: the launch date for Atlas is Monday.')
            self.assertEqual(proposal['turn_id'], 'launch')
            self.assertIsNone(memory.suggest_replacement('team', 'What if we change Atlas launch date to Tuesday?'))
            self.assertIsNone(memory.suggest_replacement('team', 'Correction for Orion: change the launch date to Tuesday.'))
            self.assertEqual(len(memory.turns('team')), 2)

    def test_hypothetical_stays_in_history_without_taking_a_current_slot(self):
        with LiveMemory(':memory:') as memory:
            memory.append('team', 'confirmed', 'The Atlas pickup is Friday.', topic='Atlas pickup')
            memory.append('team', 'tentative', 'What if the Atlas pickup were Monday?', topic='Atlas pickup')
            self.assertEqual(memory.recall('team', 'Atlas pickup', limit=1)['source_ids'], ['confirmed'])
            self.assertEqual(memory.recall('team', 'Atlas pickup', view='history')['source_ids'],
                             ['confirmed', 'tentative'])

    def test_recall_follows_revision_links_when_new_text_omits_query_words(self):
        with LiveMemory(':memory:') as memory:
            original = memory.append('team', 'first', 'Atlas launches Friday.')
            memory.append('team', 'second', 'Move it to Monday.', replaces='first')
            memory.append('team', 'third', 'Use Tuesday instead.', replaces='second')
            question = 'When does Atlas launch?'
            answer = memory.recall('team', question)
            self.assertEqual(answer['source_ids'], ['third'])
            self.assertNotIn('Friday', answer['context'])
            self.assertEqual(memory.recall('team', question, follow_revisions=False)['source_ids'], [])
            self.assertEqual(memory.recall('team', question, as_of=original)['source_ids'], ['first'])
            self.assertEqual(memory.recall('team', question, view='history')['source_ids'], ['first'])

    def test_fragment_edit_preserves_an_independent_fact_and_its_history(self):
        with TemporaryDirectory() as root:
            db = Path(root) / 'memory.sqlite'
            with LiveMemory(db) as memory:
                before = memory.append('team', 'old', 'Atlas launches Friday. Lin coordinates Atlas.')
                monday = memory.append('team', 'edit', 'Monday', replaces='old', old_text='Friday')
                memory.append('team', 'later', 'Tuesday', replaces='edit', old_text='Monday')
            with LiveMemory(db) as memory:
                self.assertEqual(memory.append('team', 'edit', 'Monday', replaces='old', old_text='Friday'), monday)
                current = memory.recall('team', 'When does Atlas launch and who coordinates it?')
                self.assertEqual(current['source_ids'], ['later'])
                self.assertIn('Atlas launches Tuesday. Lin coordinates Atlas.', current['context'])
                self.assertEqual(current['records'][0]['old_text'], 'Monday')
                self.assertEqual(current['records'][0]['replacement_text'], 'Tuesday')
                past = memory.recall('team', 'Atlas launch', as_of=before)
                self.assertIn('Friday. Lin coordinates Atlas.', past['context'])

    def test_fragment_edit_rejects_missing_ambiguous_and_stale_targets(self):
        with LiveMemory(':memory:') as memory:
            memory.append('team', 'old', 'Atlas is on Friday. Friday is also the review day.')
            with self.assertRaisesRegex(ValueError, 'exactly once'):
                memory.append('team', 'ambiguous', 'Monday', replaces='old', old_text='Friday')
            with self.assertRaisesRegex(ValueError, 'exactly once'):
                memory.append('team', 'missing', 'Monday', replaces='old', old_text='Thursday')
            memory.append('team', 'edit', 'is on Monday', replaces='old', old_text='is on Friday')
            with self.assertRaisesRegex(ValueError, 'newer version'):
                memory.append('team', 'stale', 'is on Sunday', replaces='old', old_text='is on Friday')
            self.assertEqual([r['turn_id'] for r in memory.turns('team')], ['old', 'edit'])

    def test_mark_is_timed_scoped_and_reversible(self):
        with LiveMemory(':memory:') as memory:
            old = memory.append('team', 'old', 'Atlas launches Friday. Lin coordinates Atlas.')
            flagged = memory.mark('team', 'flag', 'old', 'Friday')
            current = memory.recall('team', 'Atlas launch')
            self.assertEqual(current['as_of'], flagged)
            self.assertEqual(current['source_ids'], ['old'])
            self.assertIn('launches [unverified]. Lin coordinates Atlas.', current['context'])
            self.assertIn('launches [unverified: Friday]', memory.recall('team', 'Atlas launch',
                          uncertainty='annotate')['context'])
            self.assertIn('Friday', memory.recall('team', 'Atlas launch', as_of=old)['context'])
            self.assertIn('Friday', memory.recall('team', 'Atlas launch', view='history')['context'])
            memory.mark('team', 'check', 'old', 'Friday', state='confirmed')
            self.assertIn('Friday', memory.recall('team', 'Atlas launch')['context'])
            self.assertEqual(memory.recall('team', 'Atlas launch', as_of=flagged), current)

    def test_correction_resolves_reviewed_value_but_keeps_other_flags(self):
        with LiveMemory(':memory:') as memory:
            memory.append('team', 'first', 'Atlas launches Friday. Lin coordinates Atlas.')
            memory.mark('team', 'f1', 'first', 'Friday')
            memory.mark('team', 'f2', 'first', 'Lin')
            memory.append('team', 'second', 'next Monday', replaces='first', old_text='Friday')
            context = memory.recall('team', 'Atlas launch coordinator')['context']
            self.assertIn('next Monday. [unverified] coordinates Atlas.', context)
            memory.mark('team', 'confirmed', 'second', 'Lin', state='confirmed')
            self.assertIn('next Monday. Lin coordinates Atlas.', memory.recall('team', 'Atlas launch')['context'])
            with self.assertRaisesRegex(ValueError, 'current statement'):
                memory.mark('team', 'stale', 'first', 'Friday')

    def test_auto_view_keeps_old_value_for_explicit_historical_questions(self):
        with LiveMemory(':memory:') as memory:
            memory.append('team', 'start', 'The Atlas launch goal was Friday.')
            memory.append('team', 'change', 'The Atlas launch goal is now Monday.', replaces='start')
            earlier = memory.recall('team', 'What was my previous Atlas launch goal?', view='auto')
            self.assertIn('Friday', earlier['context'])
            prior = memory.recall('team', 'What was the Atlas launch goal before I updated it?', view='auto')
            self.assertIn('Friday', prior['context'])
            current = memory.recall('team', 'What is the current Atlas launch goal?', view='auto')
            self.assertEqual(current['source_ids'], ['change'])

    def test_before_update_uses_the_effective_version_at_that_boundary(self):
        with LiveMemory(':memory:') as memory:
            memory.append('team', 'v1', 'Atlas launches Friday.')
            seq = memory.append('team', 'v2', 'Atlas launches Monday.', replaces='v1')
            memory.append('team', 'v3', 'Atlas launches Tuesday.', replaces='v2')
            memory.mark('team', 'flag', 'v3', 'Tuesday')
            q = 'Before I updated the Atlas launch, when was it?'
            old = memory.recall('team', q, view='auto', before_update='v3')
            self.assertEqual(old['as_of'], seq)
            self.assertEqual(old['source_ids'], ['v2'])
            self.assertIn('Monday', old['context'])
            self.assertEqual(memory.recall('team', q, before_update='v2')['source_ids'], ['v1'])
            with self.assertRaisesRegex(ValueError, 'confirmed revision'):
                memory.recall('team', q, before_update='flag')
            with self.assertRaisesRegex(ValueError, 'confirmed revision'):
                memory.recall('other', q, before_update='v2')
            with self.assertRaisesRegex(ValueError, 'either'):
                memory.recall('team', q, before_update='v3', as_of=seq)

    def test_versions_keeps_older_matches_behind_the_effective_version_at_each_turn(self):
        with LiveMemory(':memory:') as memory:
            first = memory.append('school', 'first', 'Math class is Tuesday. Lin teaches the class.')
            for i in range(98):
                memory.append('school', f'background-{i}', f'Unrelated lunch message {i}.')
            second = memory.append('school', 'second', 'It moved to Friday.', replaces='first')
            memory.append('school', 'third', 'It moved to Thursday.', replaces='second')
            question = 'When does math class meet?'
            self.assertEqual(first, 1)
            self.assertEqual(second, 100)
            at_second = memory.recall('school', question, view='versions', as_of=second, limit=2)
            self.assertEqual(at_second['source_ids'], ['second', 'first'])
            self.assertIn('[second] turn 100 | latest in chain', at_second['context'])
            self.assertIn('Lin teaches', at_second['context'])
            newest = memory.recall('school', question, view='versions', limit=3)
            self.assertEqual(newest['source_ids'], ['third', 'second', 'first'])
            self.assertEqual(memory.recall('school', question, view='versions', limit=1)['source_ids'], ['third'])
            self.assertEqual(memory.recall('school', question, view='versions', as_of=first)['source_ids'], ['first'])
            timeline = memory.recall('school', question, view='timeline', limit=3)
            self.assertEqual(timeline['source_ids'], ['first', 'second', 'third'])
            self.assertIn('[second] turn 100 | immediately previous', timeline['context'])
            self.assertLessEqual(len(timeline['context'].encode()), len(newest['context'].encode()))
            prior_timeline = memory.recall('school', question, view='timeline', as_of=second, limit=2)
            self.assertIn('[first] turn 1 | immediately previous', prior_timeline['context'])
            self.assertIn('[second] turn 100 | latest in chain', prior_timeline['context'])
            packed_timeline = memory.recall('school', question, view='timeline', as_of=second, limit=2,
                                            context_fits=lambda context: 'earlier in chain' not in context)
            self.assertEqual(packed_timeline['context'], prior_timeline['context'])
            linked_history = memory.recall('school', question, view='linked_history', limit=3)
            self.assertEqual(linked_history['source_ids'], ['first', 'second', 'third'])
            self.assertNotIn('in chain', linked_history['context'])
            allowed = '[second] turn 100 | It moved to Friday.'
            packed = memory.recall('school', question, view='linked_history', limit=3, candidate_limit=1,
                                   context_fits=lambda context: len(context) <= len(allowed))
            self.assertEqual(packed['context'], allowed)

    def test_confirmed_revision_search_key_finds_the_chain_without_showing_the_key_as_evidence(self):
        with LiveMemory(':memory:') as memory:
            old = memory.append('school', 'old', 'The QX group meets Tuesday.')
            new = memory.append('school', 'new', 'We will meet Friday instead.', replaces='old',
                                search_key='algebra class schedule')
            self.assertEqual(memory.append('school', 'new', 'We will meet Friday instead.', replaces='old',
                                           search_key='algebra class schedule'), new)
            with self.assertRaisesRegex(ValueError, 'different contents'):
                memory.append('school', 'new', 'We will meet Friday instead.', replaces='old', search_key='biology')
            self.assertEqual(memory.recall('school','algebra class',view='versions')['source_ids'], [])
            prior = memory.recall('school','algebra class',view='indexed_versions',as_of=old)
            self.assertEqual(prior['source_ids'], [])
            indexed = memory.recall('school','algebra class',view='indexed_versions')
            self.assertEqual(indexed['source_ids'], ['new','old'])
            self.assertNotIn('algebra class schedule',indexed['context'])

    def test_auto_boundary_selects_the_field_and_the_requested_revision(self):
        with LiveMemory(':memory:') as memory:
            memory.append('team', 'start', 'Atlas launch date is Friday. Atlas coordinator is Lin.')
            memory.append('team', 'date1', 'Monday', replaces='start', old_text='Friday')
            memory.append('team', 'person', 'June', replaces='date1', old_text='Lin')
            memory.append('team', 'date2', 'Wednesday', replaces='person', old_text='Monday')
            previous = memory.recall('team', 'What was the previous Atlas launch date?', view='auto')
            oldest = memory.recall('team', 'What was the original Atlas launch date?', view='auto')
            coordinator = memory.recall('team', 'What was the previous Atlas coordinator name?', view='auto')
            self.assertEqual(previous['before_update'], 'date2')
            self.assertIn('date is Monday', previous['context'])
            self.assertEqual(oldest['before_update'], 'date1')
            self.assertIn('date is Friday', oldest['context'])
            self.assertEqual(coordinator['before_update'], 'person')
            self.assertIn('coordinator is Lin', coordinator['context'])
            unclear = memory.recall('team', 'What was it before I changed it?', view='auto')
            self.assertNotIn('before_update', unclear)


if __name__ == '__main__':
    unittest.main()
