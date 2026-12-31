import ast
import copy
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from open_webui.utils import context_budget as budget
from test_context_compaction import compaction, CONFIG, SOURCE


POLICY = {
    'aliases': ['test-alias'],
    'context_window_tokens': 1000,
    'default_output_tokens': 50,
    'maximum_output_tokens': 100,
    'summary_output_tokens': 50,
    'estimation_margin_tokens': 100,
    'input_compaction_threshold': 300,
    'input_compaction_cap': 700,
}


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'policy.json'
        self.path.write_text(json.dumps({'version': 1, 'models': {'test-model': POLICY}}))
        self.environment = patch.dict(os.environ, {'CONTEXT_BUDGET_POLICY_FILE': str(self.path)})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        budget._load_budget_policies.cache_clear()
        self.addCleanup(budget._load_budget_policies.cache_clear)
        self.policy = {**POLICY, 'model_id': 'test-model'}

    def test_scoping_and_disabled_behavior(self):
        for model in ({'id': 'test-model'}, {'id': 'test-alias'}, {'id': 'profile', 'info': {'base_model_id': 'test-model'}}):
            self.assertEqual(budget.resolve_context_budget_policy(model), self.policy)
        self.assertIsNone(budget.resolve_context_budget_policy({'id': 'unconfigured'}))
        payload = {'max_tokens': -1, 'previous_response_id': 'hidden'}
        self.assertIs(budget.apply_context_budget_policy(payload, None), payload)
        with patch.dict(os.environ, {'CONTEXT_BUDGET_POLICY_FILE': ''}):
            self.assertIsNone(budget.resolve_context_budget_policy({'id': 'test-model'}))

    def test_invalid_file_schema_and_limits_fail_visibly_even_for_unconfigured_models(self):
        documents = [
            {'version': True, 'models': {}},
            {'version': 2, 'models': {}},
            {'version': 1, 'models': {'test-model': {**POLICY, 'maximum_output_tokens': True}}},
            {'version': 1, 'models': {'test-model': {**POLICY, 'input_compaction_cap': 900}}},
            {'version': 1, 'models': {'test-model': {**POLICY, 'summary_output_tokens': 101}}},
            {'version': 1, 'models': {'test-model': {**POLICY, 'aliases': ['test-model']}}},
            {'version': 1, 'models': {'a': POLICY, 'b': POLICY}},
            {'version': 1, 'models': {'a': {**POLICY, 'unexpected': 1}}},
        ]
        for document in documents:
            with self.subTest(document=document):
                self.path.write_text(json.dumps(document))
                budget._load_budget_policies.cache_clear()
                with self.assertRaises(budget.ContextCompactionError):
                    budget.resolve_context_budget_policy({'id': 'unconfigured'})
        for value in ('{"version":1,"version":1,"models":{}}', '{broken'):
            self.path.write_text(value)
            budget._load_budget_policies.cache_clear()
            with self.assertRaises(budget.ContextCompactionError):
                budget.resolve_context_budget_policy({'id': 'test-model'})
        with patch.dict(os.environ, {'CONTEXT_BUDGET_POLICY_FILE': 'relative.json'}):
            with self.assertRaises(budget.ContextCompactionError):
                budget.resolve_context_budget_policy({'id': 'test-model'})
        self.path.unlink()
        budget._load_budget_policies.cache_clear()
        with self.assertRaises(budget.ContextCompactionError):
            budget.resolve_context_budget_policy({'id': 'test-model'})

    def test_model_capacity_and_conflicting_metadata_rejected(self):
        with self.assertRaises(budget.ContextCompactionError):
            budget.resolve_context_budget_policy({'id': 'test-model', 'max_model_len': 999})
        self.path.write_text(json.dumps({'version': 1, 'models': {
            'test-model': POLICY, 'other': {**POLICY, 'aliases': []},
        }}))
        budget._load_budget_policies.cache_clear()
        with self.assertRaises(budget.ContextCompactionError):
            budget.resolve_context_budget_policy({'id': 'test-model', 'info': {'base_model_id': 'other'}})

    def test_output_limits_and_hidden_state(self):
        payload = {}
        budget.apply_context_budget_policy(payload, self.policy)
        self.assertEqual(payload, {'max_tokens': 50})
        for payload in ({'max_tokens': True}, {'max_tokens': '50'}, {'max_tokens': 0}, {'max_tokens': 101},
                        {'max_output_tokens': 50}, {'previous_response_id': 'hidden'}):
            with self.subTest(payload=payload), self.assertRaises(budget.ContextCompactionError):
                budget.apply_context_budget_policy(payload, self.policy)
        summary = {'max_completion_tokens': 100, 'max_output_tokens': 100}
        budget.apply_context_budget_policy(summary, self.policy, summary=True)
        self.assertEqual(summary, {'max_tokens': 50})

    def test_request_capacity_cannot_widen_policy_or_use_stale_usage(self):
        messages = [{'role': 'assistant', 'content': 'x' * 400, 'usage': {'prompt_tokens': 1}}]
        payload = {'messages': messages, 'options': {'num_ctx': 10000}, 'max_tokens': 100}
        result = compaction.estimate_request_budget(messages, '', None, payload, budget_policy=self.policy)
        self.assertEqual(result['capacity_tokens'], 1000)
        self.assertEqual(result['source'], 'estimated')
        self.assertGreater(result['input_tokens'], 100)
        self.assertEqual(result['budget_tokens'], result['input_tokens'] + 200)
        payload['options']['num_ctx'] = 500
        self.assertEqual(compaction.estimate_context_breakdown(payload, None, budget_policy=self.policy)['capacity_tokens'], 500)

    async def test_soft_trigger_preserves_recent_span_and_defers_only_bounded_input(self):
        messages = [{'role': role, 'content': 'x' * 240} for role in ['user', 'assistant'] * 4]
        with patch.object(compaction, '_load_config', AsyncMock(return_value=CONFIG)):
            split = await compaction.split_messages(messages, {}, form_data={'messages': messages}, budget_policy=self.policy)
            self.assertTrue(split.compacted)
            self.assertEqual(split.messages, messages[-2:])
            self.assertEqual(split.budget['compaction_input_threshold'], 300)
            protected = [{'role': role, 'content': 'x' * 1300} for role in ('user', 'assistant')]
            deferred = await compaction.split_messages(
                protected, {}, form_data={'messages': protected}, budget_policy=self.policy
            )
            self.assertEqual(deferred.status, 'deferred_bounded')
            self.assertEqual(deferred.messages, protected)
            self.assertFalse(deferred.compacted)
            self.assertLessEqual(deferred.budget['input_tokens'], 700)
            oversize = {'messages': messages, 'tools': [{'description': 'x' * 2400}]}
            with self.assertRaises(budget.ContextCompactionError):
                await compaction.split_messages(messages, {}, form_data=oversize, budget_policy=self.policy)
        with patch.object(compaction, '_load_config', AsyncMock(return_value={**CONFIG, 'enable': False})):
            with self.assertRaises(budget.ContextCompactionError):
                await compaction.split_messages(messages, {}, budget_policy=self.policy)

    async def test_summary_must_fit_before_checkpoint_persistence(self):
        messages = [{'role': 'user', 'id': 'checkpoint', 'content': 'recent'}]
        before = {
            'policy_model_id': 'test-model', 'system': 0, 'tools': 0, 'retained_input_tokens': 50,
            'output_reserve': 50, 'estimation_margin_tokens': 100, 'capacity_tokens': 1000,
            'compaction_input_cap': 700,
        }
        split = compaction.MessageSplit([], None, [{'role': 'user', 'content': 'old'}], messages, budget=before)
        write = AsyncMock()
        with (
            patch.object(compaction, '_load_config', AsyncMock(return_value=CONFIG)),
            patch.object(compaction, '_generate_summary', AsyncMock(return_value='x' * 4000)),
            patch.object(compaction.Chats, 'upsert_message_to_chat_by_id_and_message_id', write, create=True),
        ):
            with self.assertRaises(budget.ContextCompactionError):
                await compaction.compact_messages(None, None, None, split, {'chat_id': 'saved'}, 'test-model', {})
        write.assert_not_awaited()
        self.assertEqual(split.messages, messages)

    async def test_valid_replacement_above_soft_trigger_fits_cap(self):
        before = {
            'policy_model_id': 'test-model', 'system': 0, 'tools': 0, 'retained_input_tokens': 100,
            'output_reserve': 50, 'estimation_margin_tokens': 100, 'capacity_tokens': 1000,
            'compaction_input_cap': 700,
        }
        split = compaction.MessageSplit([], None, [{'role': 'user', 'content': 'old'}],
                                        [{'role': 'user', 'content': 'recent'}], budget=before)
        with (
            patch.object(compaction, '_load_config', AsyncMock(return_value=CONFIG)),
            patch.object(compaction, '_generate_summary', AsyncMock(return_value='x' * 1200)),
        ):
            messages, summary, dropped = await compaction.compact_messages(
                None, None, None, split, {}, 'test-model', {}
            )
        self.assertEqual(summary, 'x' * 1200)
        self.assertEqual(messages, split.messages)
        self.assertEqual(dropped, split.compacted)
        self.assertGreater(compaction._estimate_tokens(f'[CONVERSATION SUMMARY]\n{summary}') + 100, 300)

    async def test_guarded_summary_uses_one_bounded_text_request_without_history_replay(self):
        completion = AsyncMock(return_value={'choices': [{
            'finish_reason': 'stop', 'message': {'content': 'valid summary'},
        }]})
        models = {'test-model': {'id': 'test-model'}}
        with (
            patch.dict('sys.modules', {
                'open_webui.utils.chat': types.SimpleNamespace(generate_chat_completion=completion),
                'open_webui.utils.models': types.SimpleNamespace(add_tether_model=AsyncMock(return_value=models)),
            }),
            patch.object(compaction.Config, 'get_many', AsyncMock(return_value={}), create=True),
        ):
            result = await compaction._generate_summary(
                types.SimpleNamespace(state=types.SimpleNamespace()), {'messages': [], 'tools': [{'name': 'large'}]},
                None, 'test-model', models, [{'role': 'user', 'content': 'old'}],
                [{'role': 'user', 'content': 'recent'}], None, 'Short summary instruction.',
            )
            self.assertEqual(result, 'valid summary')
            payload = completion.call_args.kwargs['form_data']
            self.assertEqual(payload['max_tokens'], 50)
            self.assertEqual(len(payload['messages']), 1)
            self.assertNotIn('tools', payload)
            completion.reset_mock()
            with self.assertRaises(budget.ContextCompactionError):
                await compaction._generate_summary(
                    types.SimpleNamespace(state=types.SimpleNamespace()), None, None, 'test-model', models,
                    [{'role': 'user', 'content': 'old'}], [{'role': 'user', 'content': 'recent'}],
                    None, 'x' * 4000,
                )
            completion.assert_not_awaited()

    def middleware_admission(self, function_name):
        tree = ast.parse(SOURCE.with_name('middleware.py').read_text())
        function = next(node for node in tree.body if getattr(node, 'name', '') == function_name)
        candidates = [
            node for node in ast.walk(function)
            if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == 'context_budget_policy'
            and any(isinstance(child, ast.Call) and getattr(child.func, 'id', '') == 'ensure_context_capacity'
                    for child in ast.walk(node))
        ]
        block = copy.deepcopy(candidates[-1])
        wrapper = ast.AsyncFunctionDef(
            name='admit', args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=[block], decorator_list=[],
        )
        namespace = {
            'context_budget_policy': self.policy,
            'form_data': {}, 'new_form_data': {}, 'context_summary': None, 'model': {},
            'metadata': {}, 'event_emitter': AsyncMock(), 'log': Mock(),
            'ContextCompactionError': budget.ContextCompactionError,
            'apply_context_budget_policy': budget.apply_context_budget_policy,
            'ensure_context_capacity': budget.ensure_context_capacity,
            'estimate_context_breakdown': compaction.estimate_context_breakdown,
            'record_compaction_failure': AsyncMock(),
        }
        exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), 'middleware', 'exec'), namespace)
        return namespace

    async def test_actual_initial_and_tool_loop_final_admission_blocks(self):
        for name in ('process_chat_payload', 'streaming_chat_response_handler'):
            namespace = self.middleware_admission(name)
            key = 'form_data' if name == 'process_chat_payload' else 'new_form_data'
            namespace[key] = {'messages': [{'role': 'user', 'content': 'x' * 4000}]}
            with self.subTest(path=name), self.assertRaises(budget.ContextCompactionError):
                await namespace['admit']()
            namespace['record_compaction_failure'].assert_awaited_once()
            namespace[key] = {'messages': [{'role': 'user', 'content': 'small'}]}
            await namespace['admit']()
            self.assertEqual(namespace[key]['max_tokens'], 50)
            namespace[key]['previous_response_id'] = 'hidden'
            with self.assertRaises(budget.ContextCompactionError):
                await namespace['admit']()
            namespace['context_budget_policy'] = None
            await namespace['admit']()

    async def test_actual_compact_history_scoped_failure_is_not_best_effort(self):
        tree = ast.parse(SOURCE.with_name('middleware.py').read_text())
        process = next(node for node in tree.body if getattr(node, 'name', '') == 'process_chat_payload')
        closure = copy.deepcopy(next(node for node in process.body if getattr(node, 'name', '') == 'compact_history'))
        factory = ast.parse(
            'def factory():'
            '\n    compaction_attempt = None\n    compacted_payload = None\n    return compact_history\n'
        )
        factory.body[0].body.insert(-1, closure)
        split = compaction.MessageSplit([], None, [{'role': 'user', 'content': 'old'}],
                                        [{'role': 'user', 'content': 'new'}], budget={'input_tokens': 400})
        namespace = {
            'context_budget_policy': self.policy, 'metadata': {'include_file_context': False},
            'model': {}, 'chat_system_prompt': '', 'split_messages': AsyncMock(return_value=split),
            'compact_messages': AsyncMock(side_effect=ValueError('bad summary')),
            'form_data': {'model': 'test-model'}, 'initial_output': [],
            'output_id': lambda prefix: prefix, 'emit_initial_output': AsyncMock(),
            'event_emitter': AsyncMock(), 'record_compaction_failure': AsyncMock(),
            'ContextCompactionError': budget.ContextCompactionError, 'time': __import__('time'),
            'request': types.SimpleNamespace(app=types.SimpleNamespace(state=types.SimpleNamespace(MODELS={}))),
            'user': None, 'log': Mock(), 'history_messages': [], 'context_summary': None,
        }
        exec(compile(ast.fix_missing_locations(factory), 'middleware', 'exec'), namespace)
        function = namespace['factory']()
        # No prefix mapping is needed for the early path in this fixture.
        with patch.dict(namespace, {
            'apply_summary_checkpoint': AsyncMock(return_value=([], None)),
            'sanitize_tool_pairs': lambda messages: messages,
            'process_messages_with_output': lambda messages, **kwargs: messages,
            'get_reasoning_format': lambda model: None,
        }):
            with self.assertRaises(budget.ContextCompactionError):
                await function([], None)
        namespace['record_compaction_failure'].assert_awaited()


if __name__ == '__main__':
    unittest.main()
