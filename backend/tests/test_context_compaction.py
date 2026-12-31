import copy
import ast
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi.responses import JSONResponse


SOURCE = Path(__file__).resolve().parents[1] / 'open_webui' / 'utils' / 'context_compaction.py'


def load_compaction():
    dependencies = {
        'open_webui.models.chats': types.SimpleNamespace(Chats=types.SimpleNamespace()),
        'open_webui.models.config': types.SimpleNamespace(Config=types.SimpleNamespace()),
        'open_webui.utils.chat_id': types.SimpleNamespace(is_saved_chat_id=lambda value: value == 'saved'),
        'open_webui.utils.json_codec': types.SimpleNamespace(JSONCodec=json),
        'open_webui.utils.misc': types.SimpleNamespace(
            convert_output_to_messages=lambda output: [],
            get_content_from_message=lambda message: message.get('content') or '',
            get_last_user_message=lambda messages: '',
            get_message_list=lambda messages, current: list(messages.values()),
            get_system_prompt_from_message=lambda message: message.get('content') or '',
            is_empty_reply=lambda message: False,
        ),
        'open_webui.utils.payload': types.SimpleNamespace(apply_params_to_form_data=lambda payload, *args: payload),
        'open_webui.utils.task': types.SimpleNamespace(
            prompt_template=AsyncMock(side_effect=lambda template, user: template),
            prompt_variables_template=lambda template, variables: template,
            replace_messages_variable=lambda template, *args: template,
            replace_prompt_variable=lambda template, *args: template,
        ),
    }
    spec = importlib.util.spec_from_file_location('_compaction_under_test', SOURCE)
    result = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {**dependencies, spec.name: result}):
        spec.loader.exec_module(result)
    return result


compaction = load_compaction()
CONFIG = {
    'enable': True, 'token_threshold': 100, 'token_cap': 200,
    'retention_percentage': 30, 'prompt_template': '',
}


class CompactionTests(unittest.IsolatedAsyncioTestCase):
    def test_summary_requires_completed_final_text(self):
        valid = {'choices': [{'finish_reason': 'stop', 'message': {'content': ' factual summary '}}]}
        self.assertEqual(compaction._response_text(valid), 'factual summary')
        invalid = [
            None, {}, {'error': 'provider failed'},
            JSONResponse({'error': 'failed'}, status_code=500),
            {'choices': [{'finish_reason': 'length', 'message': {'content': 'truncated'}}]},
            {'choices': [{'finish_reason': 'stop', 'message': {'reasoning_content': 'not final'}}]},
            {'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok": false}'}}]},
            {'status': 'incomplete', 'output': []},
        ]
        for response in invalid:
            with self.subTest(response=response), self.assertRaises(ValueError):
                compaction._response_text(response)
        self.assertEqual(compaction._response_text({
            'status': 'completed', 'output': [{
                'type': 'message', 'status': 'completed',
                'content': [{'type': 'output_text', 'text': 'summary'}],
            }],
        }), 'summary')

    async def test_invalid_summary_never_writes_checkpoint(self):
        messages = [{'role': 'user', 'id': 'checkpoint', 'content': 'recent'}]
        split = compaction.MessageSplit([], 'previous', [{'role': 'user', 'content': 'old'}], messages)
        write = AsyncMock()
        with (
            patch.object(compaction, '_load_config', AsyncMock(return_value=CONFIG)),
            patch.object(compaction, '_generate_summary', AsyncMock(return_value='{"error":"failed"}')),
            patch.object(compaction.Chats, 'upsert_message_to_chat_by_id_and_message_id', write, create=True),
        ):
            with self.assertRaises(ValueError):
                await compaction.compact_messages(None, None, None, split, {'chat_id': 'saved'}, 'model', {})
        write.assert_not_awaited()
        self.assertEqual(split.summary, 'previous')
        self.assertEqual(split.messages, messages)

    def test_incomplete_or_malformed_usage_cannot_suppress_estimation(self):
        for usage in (
            {'prompt_tokens': 'bad'}, {'prompt_tokens': 100, 'incomplete': True},
            {'completion_tokens': 100}, {'prompt_tokens': -20},
        ):
            self.assertEqual(compaction._usage_token_count(usage), 0)
        self.assertEqual(compaction._usage_token_count({'prompt_n': 20, 'cache_n': 30, 'predicted_n': 5}), 55)
        self.assertEqual(compaction._usage_token_count({'input_tokens': 20, 'output_tokens': -5}), 20)

    def test_budget_counts_tools_all_system_messages_and_output_separately(self):
        payload = {
            'messages': [
                {'role': 'system', 'content': 'x' * 40},
                {'role': 'system', 'content': 'y' * 40},
                {'role': 'user', 'content': 'z' * 40},
            ],
            'tools': [{'type': 'function', 'function': {'name': 'large', 'description': 'x' * 400}}],
            'max_tokens': 60,
        }
        budget = compaction.estimate_context_breakdown(payload, None)
        self.assertEqual(budget['system'], 20)
        self.assertGreater(budget['tools'], 100)
        self.assertEqual(budget['messages'], 14)
        self.assertEqual(budget['budget_tokens'], budget['input_tokens'] + 60)
        self.assertEqual(budget['capacity_safety'], 'not_verified')

    async def test_fixed_schema_floor_skips_without_dropping_history(self):
        messages = [{'role': role, 'content': 'x' * 160} for role in ['user', 'assistant'] * 3]
        payload = {'messages': messages, 'tools': [{'description': 'x' * 800}]}
        with patch.object(compaction, '_load_config', AsyncMock(return_value=CONFIG)):
            split = await compaction.split_messages(messages, {}, form_data=payload)
        self.assertEqual(split.status, 'skipped_irreducible')
        self.assertEqual(split.messages, messages)
        self.assertFalse(split.compacted)

    def test_tool_round_boundary_waits_for_all_parallel_results(self):
        messages = [
            {'role': 'user', 'content': 'start'},
            {'role': 'assistant', 'tool_calls': [{'id': 'a'}, {'id': 'b'}]},
            {'role': 'tool', 'tool_call_id': 'a', 'content': 'first'},
            {'role': 'assistant', 'tool_calls': [{'id': 'c'}]},
            {'role': 'tool', 'tool_call_id': 'b', 'content': 'second'},
            {'role': 'tool', 'tool_call_id': 'c', 'content': 'third'},
            {'role': 'assistant', 'tool_calls': [{'id': 'd'}]},
            {'role': 'tool', 'tool_call_id': 'd', 'content': 'last'},
        ]
        self.assertNotIn(3, compaction._tool_safe_boundaries(messages))
        self.assertEqual(compaction._find_compaction_boundary(messages, 10), 6)

    async def test_manual_compaction_keeps_call_and_results_at_persisted_boundary(self):
        messages = {
            'old': {'id': 'old', 'role': 'user', 'content': 'old'},
            'call': {'id': 'call', 'role': 'assistant', 'tool_calls': [{'id': 'a'}, {'id': 'b'}]},
            'a': {'id': 'a', 'role': 'tool', 'tool_call_id': 'a'},
            'b': {'id': 'b', 'role': 'tool', 'tool_call_id': 'b'},
        }
        write = AsyncMock()
        generate = AsyncMock(return_value='valid checkpoint')
        with (
            patch.object(compaction, '_load_config', AsyncMock(return_value=CONFIG)),
            patch.object(compaction.Chats, 'get_messages_map_by_chat_id', AsyncMock(return_value=messages), create=True),
            patch.object(compaction.Chats, 'upsert_message_to_chat_by_id_and_message_id', write, create=True),
            patch.object(compaction, '_generate_summary', generate),
        ):
            result = await compaction.compact_chat_branch(
                None, None, types.SimpleNamespace(id='saved', chat={}, current_message_id='b'), 'model', {}
            )
        self.assertEqual(result['kept_messages'], 3)
        self.assertEqual(write.call_args.args[1], 'call')
        self.assertEqual(generate.call_args.args[6], list(messages.values())[1:])

    def test_failed_marker_cannot_trim_history(self):
        messages = [
            {'id': 'old', 'role': 'user', 'content': 'old'},
            {'id': 'reply', 'role': 'assistant', 'output': [{
                'type': 'open_webui:context_compaction', 'status': 'failed',
                'summary': 'not committed', 'call_id': 'a',
            }]},
        ]
        self.assertEqual(compaction._apply_latest_summary_checkpoint(messages), (messages, None))

    def test_copied_prefix_can_trim_but_rewritten_prefix_cannot(self):
        history = [{'role': 'user', 'content': 'old'}, {'role': 'user', 'content': 'recent'}]
        payload = [{'role': 'system', 'content': 'system'}, *copy.deepcopy(history)]
        self.assertEqual(compaction.trim_compacted_prefix(payload, history, 1), [payload[0], payload[2]])
        payload[1]['content'] = 'rewritten'
        with self.assertRaises(ValueError):
            compaction.trim_compacted_prefix(payload, history, 1)

    def test_summary_replacement_preserves_filter_additions_and_rejects_missing_checkpoint(self):
        payload = [{'role': 'system', 'content': 'filter\n[CONVERSATION SUMMARY]\nold'}]
        result = compaction.replace_summary_in_messages(payload, 'old', 'new')
        self.assertEqual(result[0]['content'], 'filter\n[CONVERSATION SUMMARY]\nnew')
        self.assertEqual(payload[0]['content'], 'filter\n[CONVERSATION SUMMARY]\nold')
        with self.assertRaises(ValueError):
            compaction.replace_summary_in_messages(payload, 'missing', 'new')

    async def test_failed_accounting_reports_zero_drops_and_persists_numeric_breakdown(self):
        emitter, write = AsyncMock(), AsyncMock()
        budget = {'system': 1, 'tools': 2, 'messages': 3, 'input_tokens': 6, 'output_reserve': 4}
        with (
            patch.object(compaction, '_load_config', AsyncMock(return_value=CONFIG)),
            patch.object(compaction.Chats, 'upsert_message_to_chat_by_id_and_message_id', write, create=True),
        ):
            await compaction.record_compaction_accounting(
                {'chat_id': 'saved', 'message_id': 'reply'}, emitter, budget, budget,
                status='failed', dropped=5, kept=10,
            )
        accounting = emitter.call_args.args[0]['data']['context_compaction_accounting']
        self.assertEqual(accounting['dropped_messages'], 0)
        self.assertEqual(accounting['kept_messages'], 10)
        self.assertEqual(write.call_args.args[2]['contextCompactionAccounting'], accounting)

    async def test_middleware_validates_filter_prefix_before_checkpoint_generation(self):
        tree = ast.parse(SOURCE.with_name('middleware.py').read_text())
        process = next(node for node in tree.body if getattr(node, 'name', '') == 'process_chat_payload')
        closure = copy.deepcopy(next(node for node in process.body if getattr(node, 'name', '') == 'compact_history'))
        factory = ast.parse(
            'def factory():\n'
            '    compaction_attempt = None\n'
            '    compacted_payload = None\n'
            '    return compact_history, lambda: compacted_payload\n'
        )
        factory.body[0].body.insert(-1, closure)
        history = [{'role': 'user', 'content': 'old'}, {'role': 'user', 'content': 'recent'}]
        split = compaction.MessageSplit([], None, history[:1], history[1:], budget={'input_tokens': 100})
        payload = {'model': 'model', 'messages': copy.deepcopy(history)}
        completion = AsyncMock(return_value=(history[1:], 'summary', history[:1]))
        namespace = {
            'time': __import__('time'), 'metadata': {'include_file_context': False},
            'form_data': payload, 'history_messages': history, 'context_summary': None,
            'model': {'id': 'model'}, 'chat_system_prompt': '',
            'context_budget_policy': None, 'ContextCompactionError': compaction.ContextCompactionError,
            'record_compaction_failure': AsyncMock(),
            'split_messages': AsyncMock(return_value=split), 'compact_messages': completion,
            'sanitize_tool_pairs': lambda messages: messages,
            'process_messages_with_output': lambda messages, **kwargs: messages,
            'get_reasoning_format': lambda model: None, 'trim_compacted_prefix': compaction.trim_compacted_prefix,
            'replace_summary_in_messages': compaction.replace_summary_in_messages,
            'event_emitter': AsyncMock(), 'emit_initial_output': AsyncMock(), 'initial_output': [],
            'output_id': lambda prefix: prefix, 'user': None,
            'request': types.SimpleNamespace(app=types.SimpleNamespace(state=types.SimpleNamespace(MODELS={}))),
            'log': Mock(),
        }
        exec(compile(ast.fix_missing_locations(factory), str(SOURCE.with_name('middleware.py')), 'exec'), namespace)
        function, state = namespace['factory']()
        await function(history, payload)
        self.assertEqual(state(), history[1:])
        completion.reset_mock()
        payload['messages'][0]['content'] = 'rewritten by filter'
        with self.assertRaises(ValueError):
            await function(history, payload)
        completion.assert_not_awaited()


if __name__ == '__main__':
    unittest.main()
