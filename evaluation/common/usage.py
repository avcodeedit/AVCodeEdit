"""Normalize reported token counters without double-counting reasoning."""
def counter(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def normalize(raw):
    u = raw.get('usage', raw)
    if 'normalized' in u:
        return u['normalized']
    if 'promptTokenCount' in u:
        from evaluation.subjective.client import usage_fields
        return usage_fields(u)
    output = counter(u.get('output_tokens', u.get('completion_tokens')))
    prompt = counter(u.get('input_tokens', u.get('prompt_tokens')))
    cache_read = counter(u.get('cache_read_input_tokens'))
    cache_write = counter(u.get('cache_creation_input_tokens'))
    if 'input_tokens' in u and (cache_read is not None or cache_write is not None):
        # Anthropic input_tokens excludes the two cache-input categories.
        prompt = None if prompt is None else prompt + (cache_read or 0) + (cache_write or 0)
    elif cache_read is None:
        cache_read = counter(u.get('input_tokens_details', u.get('prompt_tokens_details', {})).get('cached_tokens'))
    thinking = counter(u.get('reasoning_tokens'))
    if thinking is None:
        details = u.get('output_tokens_details', u.get('completion_tokens_details', {}))
        thinking = counter(details.get('reasoning_tokens', details.get('thinking_tokens')))
    return dict(input_tokens=prompt, output_tokens=output, thinking_tokens=thinking,
                cached_input_tokens=cache_read, cache_write_tokens=cache_write,
                total_tokens=(prompt + output) if prompt is not None and output is not None else None,
                thinking_included_in_output=True)
