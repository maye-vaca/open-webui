"""Opt-in context budgets supplied by the server operator, never by a chat request."""

import json
import os
from functools import lru_cache
from pathlib import Path


class ContextCompactionError(ValueError):
    def __init__(self, message: str, *, budget: dict | None = None):
        super().__init__(message)
        self.budget = budget


class ContextCompactionCapacityError(ContextCompactionError):
    pass


LIMITS = {
    'context_window_tokens', 'default_output_tokens', 'maximum_output_tokens',
    'summary_output_tokens', 'estimation_margin_tokens', 'input_compaction_threshold',
    'input_compaction_cap',
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContextCompactionError('Duplicate key in context-budget policy')
        result[key] = value
    return result


@lru_cache(maxsize=1)
def _load_budget_policies(filename: str) -> dict:
    path = Path(filename)
    if not path.is_absolute():
        raise ContextCompactionError('CONTEXT_BUDGET_POLICY_FILE must be an absolute path')
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, ValueError) as error:
        raise ContextCompactionError('Cannot read valid CONTEXT_BUDGET_POLICY_FILE') from error
    if (
        not isinstance(data, dict) or set(data) != {'version', 'models'}
        or type(data['version']) is not int or data['version'] != 1
        or not isinstance(data['models'], dict)
    ):
        raise ContextCompactionError('Context-budget policy requires version 1 and a models object')
    identifiers = set()
    for model_id, policy in data['models'].items():
        if (
            not isinstance(model_id, str) or not model_id.strip()
            or not isinstance(policy, dict) or set(policy) - (LIMITS | {'aliases'})
            or any(type(policy.get(key)) is not int or policy[key] <= 0 for key in LIMITS)
        ):
            raise ContextCompactionError('Context-budget policy requires positive integer limits')
        aliases = policy.get('aliases', [])
        if (
            not isinstance(aliases, list)
            or any(not isinstance(alias, str) or not alias.strip() for alias in aliases)
            or len(set(aliases)) != len(aliases) or model_id in aliases
            or identifiers.intersection([model_id, *aliases])
        ):
            raise ContextCompactionError('Context-budget model identifiers must be unique nonempty strings')
        identifiers.update([model_id, *aliases])
        if not (
            policy['default_output_tokens'] <= policy['maximum_output_tokens']
            and policy['summary_output_tokens'] <= policy['maximum_output_tokens']
            and policy['input_compaction_threshold'] < policy['input_compaction_cap']
            and policy['input_compaction_cap'] + policy['maximum_output_tokens']
            + policy['estimation_margin_tokens'] <= policy['context_window_tokens']
        ):
            raise ContextCompactionError('Context-budget limits cannot fit the configured window')
    return data['models']


def resolve_context_budget_policy(model: dict) -> dict | None:
    filename = os.environ.get('CONTEXT_BUDGET_POLICY_FILE')
    if filename is None or filename == '':
        return None
    policies = _load_budget_policies(filename)
    identifiers = {model.get('id'), (model.get('info') or {}).get('base_model_id')}
    matches = [
        (model_id, policy) for model_id, policy in policies.items()
        if identifiers.intersection([model_id, *policy.get('aliases', [])])
    ]
    if len(matches) > 1:
        raise ContextCompactionError('Server model metadata matches conflicting context-budget policies')
    if not matches:
        return None
    model_id, policy = matches[0]
    reported = model.get('max_model_len') or (model.get('openai') or {}).get('max_model_len')
    if reported is not None and (
        type(reported) is not int or reported < policy['context_window_tokens']
    ):
        raise ContextCompactionCapacityError('Provider model capacity is smaller than its context-budget policy')
    return {**policy, 'model_id': model_id}


def apply_context_budget_policy(form_data: dict, policy: dict | None, *, summary: bool = False) -> dict:
    if not policy:
        return form_data
    if form_data.get('previous_response_id'):
        raise ContextCompactionCapacityError('Stateful previous_response_id is unsupported by this full-payload policy')
    if summary:
        form_data.pop('max_completion_tokens', None)
        form_data.pop('max_output_tokens', None)
        form_data['max_tokens'] = policy['summary_output_tokens']
    else:
        if 'max_output_tokens' in form_data:
            raise ContextCompactionCapacityError('Use max_tokens or max_completion_tokens for this model')
        limits = [form_data[key] for key in ('max_completion_tokens', 'max_tokens') if key in form_data]
        if any(type(value) is not int or value <= 0 or value > policy['maximum_output_tokens'] for value in limits):
            raise ContextCompactionCapacityError('Requested output limit is invalid or exceeds the context-budget policy')
        if not limits:
            form_data['max_tokens'] = policy['default_output_tokens']
    return form_data


def ensure_context_capacity(budget: dict, *, input_cap: int | None = None) -> None:
    capacity = budget.get('capacity_tokens')
    if capacity and budget['budget_tokens'] > capacity:
        raise ContextCompactionCapacityError(
            'Estimated input plus output reserve and margin exceeds the configured model window; full history retained.',
            budget={**budget, 'failure_reason': 'reserved_model_capacity_exceeded'},
        )
    if input_cap is not None and budget['input_tokens'] > input_cap:
        raise ContextCompactionCapacityError(
            'Estimated input exceeds the configured input cap; full history retained.',
            budget={**budget, 'failure_reason': 'input_cap_exceeded'},
        )


if __name__ == '__main__':
    filename = os.environ.get('CONTEXT_BUDGET_POLICY_FILE')
    if not filename:
        raise ContextCompactionError('Set CONTEXT_BUDGET_POLICY_FILE to validate the server policy')
    policies = _load_budget_policies(filename)
    print(f'Context-budget policy version 1 validated ({len(policies)} models).')
