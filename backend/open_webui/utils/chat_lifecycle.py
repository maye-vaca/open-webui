"""Persisted, branch-scoped admission using the chat model's database transaction."""

import time
from contextlib import asynccontextmanager

from fastapi import HTTPException

from open_webui.models.chat_messages import ChatMessages
from open_webui.models.chats import Chats


STALE_CONTINUATION = (
    'This response has a newer descendant and cannot safely resume. '
    'Reconcile its recorded decisions in the latest conversation turn.'
)


def has_descendant(messages, message_id):
    # Parent links remain authoritative when clients leave childrenIds incomplete.
    for candidate_id, candidate in messages.items():
        if candidate_id == message_id:
            continue
        meta = candidate.get('meta') or {}
        role = candidate.get('role')
        if role not in {'user', 'assistant'} or (
            role == 'user' and (meta.get('status') == 'pending' or meta.get('internal') is True)
        ):
            continue
        parent_id = candidate.get('parentId')
        seen = {candidate_id}
        while parent_id and parent_id not in seen:
            if parent_id == message_id:
                return True
            seen.add(parent_id)
            parent_id = (messages.get(parent_id) or {}).get('parentId')
    return False


def is_stale(messages, message):
    return bool((message.get('meta') or {}).get('lifecycle_superseded_by')) or has_descendant(
        messages, message['id']
    )


def pending_calls(message):
    output = message.get('output') or []
    completed = {item.get('call_id') for item in output if item.get('type') == 'function_call_output'}
    return [
        item for item in output
        if item.get('type') == 'function_call'
        and (item.get('call_id') or item.get('id')) not in completed
        and item.get('status') in {'pending', 'queued', 'requires_approval', 'in_progress'}
    ]


def is_paused(message):
    meta = message.get('meta') or {}
    generation = meta.get('lifecycle_generation')
    if generation and meta.get('lifecycle_paused_generation') != generation:
        return False
    calls = pending_calls(message)
    return bool(calls) and not any(
        call.get('approved') or call.get('status') == 'in_progress' for call in calls
    )


@asynccontextmanager
async def edit_lifecycle_message(chat_id, message_id):
    async with Chats._chat_transaction(chat_id) as (session, chat):
        messages = await ChatMessages.get_messages_map_by_chat_id(chat_id, db=session) if chat else {}
        message = (messages or {}).get(message_id)
        was_running = message is not None and message.get('done') is False
        yield message, messages or {}, chat
        if message is not None:
            await ChatMessages.upsert_message(
                message_id, chat_id, message.get('user_id') or chat.user_id,
                Chats._clean_null_bytes(message), db=session,
            )
            if was_running and message.get('done'):
                chat.updated_at = int(time.time())


async def ensure_current_continuation(chat_id, message_id):
    async with Chats._chat_transaction(chat_id) as (session, chat):
        messages = await ChatMessages.get_messages_map_by_chat_id(chat_id, db=session) if chat else {}
        message = (messages or {}).get(message_id)
        if not message:
            raise HTTPException(404, 'Message not found.')
        if is_stale(messages, message):
            raise HTTPException(409, STALE_CONTINUATION)


async def admit_continuation(chat_id, message_id, run_id, *, generation, resume_ticket=None, model_name=None):
    async with edit_lifecycle_message(chat_id, message_id) as (message, messages, _):
        if not message:
            raise HTTPException(404, 'Message not found.')
        if is_stale(messages, message):
            raise HTTPException(409, STALE_CONTINUATION)
        meta = dict(message.get('meta') or {})
        ticket = meta.get('lifecycle_resume_ticket')
        if ticket:
            if not resume_ticket or ticket != resume_ticket:
                raise HTTPException(409, 'This continuation is already reserved by another request.')
        elif resume_ticket:
            raise HTTPException(409, 'This continuation has already been admitted.')
        elif message.get('done') is not True:
            raise HTTPException(409, 'This response is running or awaiting a tool resolution.')
        meta.pop('lifecycle_resume_ticket', None)
        meta.pop('response_ended_at', None)
        if run_id:
            meta['run_id'] = run_id
        meta['lifecycle_admitted'] = True
        meta['lifecycle_generation'] = generation
        message.update(meta=meta, done=False, error=None)
        if model_name:
            message['modelName'] = model_name


async def release_resume_claim(chat_id, message_id, resume_ticket):
    """Release only this request's unconsumed claim, never an admitted generation."""
    if not resume_ticket:
        return False
    async with Chats._chat_transaction(chat_id) as (session, chat):
        if not chat:
            return False
        messages = await ChatMessages.get_messages_map_by_message_ids(chat_id, [message_id], db=session)
        message = messages.get(message_id)
        if not message:
            return False
        meta = dict(message.get('meta') or {})
        if meta.get('lifecycle_resume_ticket') != resume_ticket:
            return False
        meta.pop('lifecycle_resume_ticket')
        meta['response_ended_at'] = time.time()
        message.update(meta=meta, done=True)
        await ChatMessages.upsert_message(
            message_id, chat_id, message.get('user_id') or chat.user_id,
            Chats._clean_null_bytes(message), db=session,
        )
        chat.updated_at = int(time.time())
        return True


async def insert_chat_turn(chat_id, user, user_message, message_ids):
    """Supersede paused ancestors in the existing turn transaction; siblings remain independent."""
    if not await Chats.has_chat_access(chat_id, user, permission='write'):
        raise HTTPException(403, 'Chat continuation is not allowed.')
    async with Chats._chat_transaction(chat_id) as (db, chat):
        if not chat:
            raise HTTPException(404, 'Chat not found.')
        messages = await ChatMessages.get_messages_map_by_chat_id(chat_id, db=db) or {}
        user_message_id = user_message.get('id') if user_message else None
        assistant_ids = [item.get('message_id') for item in message_ids]
        ids = [user_message_id, *assistant_ids] if user_message else assistant_ids
        if not all(isinstance(mid, str) and mid for mid in ids) or len(set(ids)) != len(ids):
            raise HTTPException(409, 'Message already exists or has an invalid ID.')
        for mid in assistant_ids:
            existing_reply = messages.get(mid)
            if existing_reply and (
                existing_reply.get('role') != 'assistant' or existing_reply.get('done')
                or existing_reply.get('content') or existing_reply.get('output')
                or (existing_reply.get('meta') or {}).get('lifecycle_admitted')
                or (existing_reply.get('user_id') or chat.user_id) != user.id
                or (user_message and existing_reply.get('parentId') != user_message_id)
            ):
                raise HTTPException(409, 'Message already exists or has an invalid ID.')
        existing = messages.get(user_message_id) if user_message else None
        if existing and existing.get('role') != 'user':
            raise HTTPException(403, 'You can only regenerate replies to user messages.')
        parent_id = (existing.get('parentId') if existing else user_message.get('parentId')) if user_message else None
        if parent_id is not None and parent_id not in messages:
            raise HTTPException(409, 'Parent message no longer exists.')
        changed_ancestors = {}
        ancestor_id, seen = parent_id, set()
        while ancestor_id and ancestor_id not in seen:
            seen.add(ancestor_id)
            ancestor = messages.get(ancestor_id) or {}
            if ancestor.get('role') == 'assistant':
                if (ancestor.get('meta') or {}).get('lifecycle_resume_ticket'):
                    raise HTTPException(409, 'An ancestor continuation is already reserved.')
                if is_paused(ancestor):
                    ancestor['meta'] = {
                        **(ancestor.get('meta') or {}), 'lifecycle_superseded_by': user_message_id,
                    }
                    changed_ancestors[ancestor_id] = ancestor
                elif ancestor.get('done') is False:
                    raise HTTPException(409, 'An ancestor response is still running. Queue the message or stop it first.')
            ancestor_id = ancestor.get('parentId')
        history = {'messages': messages, 'currentId': chat.current_message_id}
        turn = {}
        if user_message:
            message = existing or (
                dict(user_message) if chat.user_id == user.id else
                {key: user_message[key] for key in ('content', 'files', 'models') if key in user_message}
            )
            if not existing:
                message.update(
                    id=user_message_id, parentId=parent_id, role='user', childrenIds=[],
                    timestamp=int(time.time()), user_id=user.id, user={'id': user.id, 'name': user.name},
                )
            elif 'models' in user_message and (existing.get('user_id') or chat.user_id) == user.id:
                message = {**existing, 'models': user_message['models']}
            turn[user_message_id] = Chats.upsert_message_to_history(
                history, user_message_id, Chats._clean_null_bytes(message)
            )
        for item in message_ids:
            mid = item['message_id']
            turn[mid] = Chats.upsert_message_to_history(history, mid, {
                'id': mid, 'parentId': user_message_id, 'childrenIds': [], 'role': 'assistant',
                'content': '', 'done': False, 'model': item['model_id'], 'modelIdx': item.get('modelIdx'),
                'timestamp': int(time.time()), 'user_id': user.id,
                'meta': {**item['meta'], 'lifecycle_admitted': True},
                **({'modelName': item['modelName']} if item.get('modelName') else {}),
            })
        chat.current_message_id = history['currentId']
        chat.updated_at = int(time.time())
        for mid, message in {**changed_ancestors, **turn}.items():
            await ChatMessages.upsert_message(mid, chat_id, message.get('user_id') or chat.user_id, message, db=db)
        if parent_id:
            turn[parent_id] = history['messages'][parent_id]
            if not existing:
                await ChatMessages.upsert_message(parent_id, chat_id, chat.user_id, turn[parent_id], db=db)
        return {'messages': turn, 'currentId': history['currentId']}
