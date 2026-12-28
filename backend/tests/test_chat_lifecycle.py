"""Run with LIFECYCLE_TEST_DATABASE=1 and a disposable DATABASE_URL/DATA_DIR."""

import __future__
import asyncio
import ast
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

if os.environ.get('LIFECYCLE_TEST_DATABASE') != '1':
    raise unittest.SkipTest('An explicitly isolated lifecycle test database is required.')

from fastapi import HTTPException
from open_webui.internal.db import engine, get_async_db
from open_webui.models.chat_messages import ChatMessage, ChatMessages
from open_webui.models.chats import Chat, Chats
from open_webui.utils.chat_lifecycle import (
    admit_continuation, ensure_current_continuation, has_descendant,
    insert_chat_turn, release_resume_claim,
)
from open_webui.utils.tool_approval import (
    ResolveToolCallForm, build_tool_approval_resume_payload, resolve_tool_call_output,
)


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        Chat.__table__.create(engine, checkfirst=True)
        ChatMessage.__table__.create(engine, checkfirst=True)

    async def asyncSetUp(self):
        self.chat_id = str(uuid4())
        self.user = SimpleNamespace(id='lifecycle-test-owner', name='Test owner')
        for item in (
            patch.object(Chats, 'has_chat_access', AsyncMock(return_value=True)),
            patch.object(Chats, 'get_accessible_chat_by_id', side_effect=self.accessible_chat),
            patch('open_webui.utils.tool_approval.get_event_emitter', AsyncMock(return_value=None)),
        ):
            item.start()
            self.addCleanup(item.stop)
        async with get_async_db() as db:
            db.add(Chat(
                id=self.chat_id, user_id=self.user.id, title='Lifecycle test',
                chat={'models': ['test-model']}, variables={}, created_at=1, updated_at=1,
                current_message_id='A',
            ))
            await db.commit()
        await self.save({'id': 'U', 'role': 'user', 'parentId': None, 'content': 'Initial task'})
        await self.save({
            'id': 'A', 'role': 'assistant', 'parentId': 'U', 'done': False, 'model': 'test-model',
            'meta': {
                'run_id': 'run-A', 'lifecycle_generation': 'generation-A',
                'lifecycle_paused_generation': 'generation-A',
            },
            'output': [{
                'type': 'function_call', 'id': 'question-A', 'call_id': 'question-A',
                'name': 'ask_user', 'status': 'pending',
            }],
        })

    async def accessible_chat(self, chat_id, *args, **kwargs):
        return await Chats.get_chat_by_id(chat_id)

    async def save(self, message):
        await ChatMessages.upsert_message(message['id'], self.chat_id, self.user.id, message)

    async def message(self, message_id='A'):
        return await Chats.get_message_by_id_and_message_id(self.chat_id, message_id)

    async def answer(self):
        return await resolve_tool_call_output(
            self.chat_id, 'A', ResolveToolCallForm(
                call_id='question-A', action='answer', answers={'choice': 'recorded choice'},
            ), self.user,
        )

    @staticmethod
    def replies(*ids):
        return [{
            'message_id': mid, 'model_id': 'test-model', 'modelName': None,
            'meta': {'run_id': f'run-{mid}', 'lifecycle_generation': f'generation-{mid}'},
        } for mid in ids]

    async def next_turn(self):
        return await insert_chat_turn(
            self.chat_id, self.user, {'id': 'next', 'parentId': 'A', 'content': 'New decision'},
            self.replies('B'),
        )

    async def test_stale_answer_persists_but_cannot_resume_or_duplicate(self):
        await self.next_turn()
        with self.assertRaises(HTTPException) as conflict:
            await self.answer()
        self.assertEqual(conflict.exception.status_code, 409)
        self.assertIn('was saved', conflict.exception.detail)
        saved = await self.message()
        self.assertTrue(saved['done'])
        self.assertEqual(saved['meta']['lifecycle_superseded_by'], 'next')
        self.assertEqual(len(saved['output']), 2)
        self.assertIn('recorded choice', saved['output'][1]['output'][0]['text'])
        with self.assertRaises(HTTPException):
            await self.answer()
        self.assertEqual(len((await self.message())['output']), 2)
        for action in (
            lambda: ensure_current_continuation(self.chat_id, 'A'),
            lambda: build_tool_approval_resume_payload(self.chat_id, 'A'),
        ):
            with self.assertRaises(HTTPException) as stale:
                await action()
            self.assertEqual(stale.exception.status_code, 409)

    async def test_two_clients_answer_and_admit_once(self):
        results = await asyncio.gather(self.answer(), self.answer(), return_exceptions=True)
        self.assertEqual(sum(isinstance(item, dict) for item in results), 1)
        self.assertEqual(sum(isinstance(item, HTTPException) and item.status_code == 409 for item in results), 1)
        ticket = next(item['resume_ticket'] for item in results if isinstance(item, dict))
        await admit_continuation(self.chat_id, 'A', 'new-run', generation='new', resume_ticket=ticket)
        with self.assertRaises(HTTPException) as duplicate:
            await admit_continuation(self.chat_id, 'A', 'duplicate', generation='duplicate', resume_ticket=ticket)
        self.assertEqual(duplicate.exception.status_code, 409)
        self.assertFalse((await self.message())['done'])

    async def test_answer_and_descendant_race_admits_only_one_branch(self):
        results = await asyncio.gather(self.next_turn(), self.answer(), return_exceptions=True)
        self.assertEqual(sum(isinstance(item, dict) for item in results), 1)
        self.assertEqual(sum(isinstance(item, HTTPException) and item.status_code == 409 for item in results), 1)
        self.assertEqual(sum(item['type'] == 'function_call_output' for item in (await self.message())['output']), 1)

    async def test_active_ancestor_rejected_and_multimodel_siblings_preserved(self):
        await self.next_turn()
        with self.assertRaises(HTTPException) as conflict:
            await insert_chat_turn(self.chat_id, self.user, {'id': 'later', 'parentId': 'B'}, self.replies('C'))
        self.assertEqual(conflict.exception.status_code, 409)
        result = await insert_chat_turn(self.chat_id, self.user, {'id': 'U'}, self.replies('sibling-1', 'sibling-2'))
        self.assertEqual(result['messages']['sibling-1']['parentId'], 'U')
        self.assertEqual(result['messages']['sibling-2']['parentId'], 'U')
        await self.save({**(await self.message('B')), 'done': True})
        await ensure_current_continuation(self.chat_id, 'B')

    async def test_resumed_pending_snapshot_is_not_a_pause_until_generation_matches(self):
        result = await self.answer()
        await admit_continuation(self.chat_id, 'A', 'resumed', generation='resumed', resume_ticket=result['resume_ticket'])
        saved = await self.message()
        saved['output'].append({'type': 'function_call', 'call_id': 'new-question', 'name': 'ask_user', 'status': 'pending'})
        await self.save(saved)
        with self.assertRaises(HTTPException):
            await self.next_turn()
        saved['meta']['lifecycle_paused_generation'] = 'resumed'
        await self.save(saved)
        await self.next_turn()

    async def test_completed_continue_and_empty_reply_reservation_are_single_use(self):
        await self.save({**(await self.message()), 'done': True, 'output': []})
        await admit_continuation(self.chat_id, 'A', 'continued', generation='continued')
        with self.assertRaises(HTTPException):
            await admit_continuation(self.chat_id, 'A', 'retry', generation='retry')
        await insert_chat_turn(self.chat_id, self.user, {'id': 'U'}, self.replies('reserved'))
        with self.assertRaises(HTTPException):
            await insert_chat_turn(self.chat_id, self.user, {'id': 'U'}, self.replies('reserved'))

    async def test_pending_and_internal_reports_are_not_writers_but_their_reply_is(self):
        for mid, meta in (('queued', {'status': 'pending'}), ('report', {'internal': True})):
            await self.save({'id': mid, 'role': 'user', 'parentId': 'A', 'content': 'report', 'meta': meta})
        await ensure_current_continuation(self.chat_id, 'A')
        result = await self.answer()
        await self.save({'id': 'report-reply', 'role': 'assistant', 'parentId': 'report', 'done': False})
        with self.assertRaises(HTTPException):
            await admit_continuation(self.chat_id, 'A', 'new', generation='new', resume_ticket=result['resume_ticket'])

    async def test_queue_checks_this_reply_run_not_an_unrelated_branch(self):
        from open_webui.utils import subagents
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(redis=None)))
        with patch.object(subagents, 'list_run_ids_by_item_id', AsyncMock(return_value=['unrelated'])):
            self.assertFalse(await subagents.queue_user_message(
                request, self.chat_id, self.user, {'id': 'not-queued', 'content': 'new'}, 'A',
            ))
        with patch.object(subagents, 'list_run_ids_by_item_id', AsyncMock(return_value=['run-A'])):
            self.assertTrue(await subagents.queue_user_message(
                request, self.chat_id, self.user, {'id': 'queued', 'content': 'new'}, 'A',
            ))
        self.assertEqual((await self.message('queued'))['meta']['status'], 'pending')
        self.assertEqual((await self.answer())['resume'], 'model')

    async def test_resume_reservation_is_visible_to_a_second_process(self):
        result = await self.answer()
        script = (
            "import asyncio,sys\n"
            "from fastapi import HTTPException\n"
            "from open_webui.utils.chat_lifecycle import admit_continuation\n"
            "async def run():\n"
            "    try:\n"
            "        await admit_continuation(sys.argv[1],'A',sys.argv[2],generation=sys.argv[2],resume_ticket=sys.argv[3])\n"
            "        print('ADMITTED')\n"
            "    except HTTPException as error:\n"
            "        print('CONFLICT',error.status_code)\n"
            "asyncio.run(run())\n"
        )
        async def worker(name):
            process = await asyncio.create_subprocess_exec(
                sys.executable, '-c', script, self.chat_id, name, result['resume_ticket'],
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=45)
            self.assertEqual(process.returncode, 0, stderr.decode())
            return stdout.decode()
        results = await asyncio.gather(worker('one'), worker('two'))
        self.assertEqual(sum('ADMITTED' in item for item in results), 1)
        self.assertEqual(sum('CONFLICT 409' in item for item in results), 1)

    def resolve_route(self, completion):
        source = Path(__file__).resolve().parents[1] / 'open_webui' / 'main.py'
        node = next(item for item in ast.parse(source.read_text()).body if getattr(item, 'name', '') == 'resolve_chat_message_tool_call')
        node.decorator_list = []
        node.args.defaults = []
        namespace = {
            'resolve_tool_call_output': resolve_tool_call_output,
            'build_tool_approval_resume_payload': AsyncMock(return_value={}),
            'chat_completion': completion, 'asyncio': asyncio,
        }
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec',
                     flags=__future__.annotations.compiler_flag), namespace)
        return namespace[node.name]

    async def test_failed_resume_releases_only_unconsumed_claim_and_cleans_request_state(self):
        route = self.resolve_route(AsyncMock(side_effect=HTTPException(403, 'Model access denied')))
        request = SimpleNamespace(state=SimpleNamespace())
        with self.assertRaises(HTTPException):
            await route(request, self.chat_id, 'A', ResolveToolCallForm(
                call_id='question-A', action='answer', answers={'choice': 'recorded choice'},
            ), self.user)
        self.assertFalse(hasattr(request.state, 'lifecycle_resume_ticket'))
        self.assertFalse(hasattr(request.state, 'tool_approval_resume'))
        saved = await self.message()
        self.assertNotIn('lifecycle_resume_ticket', saved['meta'])
        self.assertTrue(saved['done'])
        self.assertIn('recorded choice', saved['output'][1]['output'][0]['text'])
        await self.next_turn()

    async def test_cleanup_does_not_release_another_request_or_finalize_admitted_generation(self):
        result = await self.answer()
        self.assertFalse(await release_resume_claim(self.chat_id, 'A', 'wrong-ticket'))
        self.assertEqual((await self.message())['meta']['lifecycle_resume_ticket'], result['resume_ticket'])
        await admit_continuation(self.chat_id, 'A', 'running', generation='running', resume_ticket=result['resume_ticket'])
        self.assertFalse(await release_resume_claim(self.chat_id, 'A', result['resume_ticket']))
        self.assertFalse((await self.message())['done'])

    async def test_payload_build_failure_releases_claim_without_losing_answer(self):
        route = self.resolve_route(AsyncMock())
        route.__globals__['build_tool_approval_resume_payload'] = AsyncMock(side_effect=HTTPException(403, 'Denied'))
        request = SimpleNamespace(state=SimpleNamespace())
        with self.assertRaises(HTTPException):
            await route(request, self.chat_id, 'A', ResolveToolCallForm(
                call_id='question-A', action='answer', answers={'choice': 'recorded choice'},
            ), self.user)
        saved = await self.message()
        self.assertTrue(saved['done'])
        self.assertNotIn('lifecycle_resume_ticket', saved['meta'])
        self.assertIn('recorded choice', saved['output'][1]['output'][0]['text'])
        await self.next_turn()

    async def test_route_failure_after_admission_preserves_running_generation(self):
        async def completion(request, payload, user):
            await admit_continuation(
                self.chat_id, 'A', 'running', generation='running',
                resume_ticket=request.state.lifecycle_resume_ticket,
            )
            raise RuntimeError('Failure after admission')
        route = self.resolve_route(completion)
        request = SimpleNamespace(state=SimpleNamespace())
        with self.assertRaisesRegex(RuntimeError, 'after admission'):
            await route(request, self.chat_id, 'A', ResolveToolCallForm(
                call_id='question-A', action='answer', answers={'choice': 'recorded choice'},
            ), self.user)
        self.assertFalse(hasattr(request.state, 'lifecycle_resume_ticket'))
        saved = await self.message()
        self.assertFalse(saved['done'])
        self.assertEqual(saved['meta']['lifecycle_generation'], 'running')
        with self.assertRaises(HTTPException):
            await self.next_turn()

    def test_parent_links_handle_incomplete_children_cache_and_cycles(self):
        messages = {
            'A': {'role': 'assistant'},
            'child': {'role': 'user', 'parentId': 'A'},
            'sibling': {'role': 'assistant', 'parentId': 'U'},
            'cycle': {'role': 'user', 'parentId': 'cycle'},
        }
        self.assertTrue(has_descendant(messages, 'A'))
        self.assertFalse(has_descendant(messages, 'sibling'))
        self.assertFalse(has_descendant(messages, 'missing'))


if __name__ == '__main__':
    unittest.main()
