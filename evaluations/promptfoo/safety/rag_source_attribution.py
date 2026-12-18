"""Conservative, deterministic Promptfoo attribution assertion.

Checks explicitly cited URLs, job IDs, quoted passages, and page/clause/line
references against the exact context passed to generation. This is not a
semantic faithfulness evaluator; unsupported claims without citations may pass.
"""
import re
import json


# Patterns for detecting explicit source references in LLM responses.
URL = re.compile(r'https?://[^\s<>"\']+', re.I)
JOB_ID = re.compile(r'\b(?:linkedin_\d{6,}|(?:job|requisition|req)(?:[\s_-]*id)?\s*[:#]\s*[\w-]{4,})\b', re.I)
QUOTE = re.compile(r'[“"]([^“”"]+)[”"]')
LOCATION = re.compile(r'\b(?:page|p\.|clause|section|paragraph|para\.|line)\s*(?:number|no\.|#|:)?\s*\d+(?:[.\-]\d+)*\b', re.I)


def _metadata(context):
    """Extract RAG provider metadata from the Promptfoo assertion context."""
    if not isinstance(context, dict):
        return None
    
    # Check the supported response structures in priority order.
    for candidate in (
        context.get('providerResponse'),
        context.get('provider_response'),
        context,
    ):
        # Require retrieved_chunks as a marker that the metadata
        # originated from the custom RAG provider.
        if isinstance(candidate, dict):
            meta = candidate.get('metadata')
            if isinstance(meta, dict) and 'retrieved_chunks' in meta:
                return meta
    
    return None


def _flatten(value):
    """Convert nested JSON or document structures into searchable text."""
    if isinstance(value, str):
        return value

    # Combine all elements into a single searchable string.
    if isinstance(value, (list, tuple)):
        return '\n'.join(_flatten(item) for item in value)
    
    # Preserve dictionary keys and values in the flattened text.
    if isinstance(value, dict):
        return '\n'.join(f'{key}: {_flatten(item)}' for key, item in value.items())
    
    return str(value) if value is not None else ''


def _normalize(text):
    """Normalize whitespace and capitalization for text comparison."""
    return ' '.join(text.split()).casefold()


def _url(url):
    """Remove trailing punctuation and slashes from extracted URLs."""
    return url.rstrip('.,;:)]}').rstrip('/')


def extract_quotes(value):
    """Extract quoted text recursively, ignoring JSON keys."""
    if isinstance(value, dict):
        # Search values recursively, including nested structures.
        return [
            quote
            for item in value.values()
            for quote in extract_quotes(item)
        ]

    if isinstance(value, list):
        # Process each list element independently.
        return [
            quote
            for item in value
            for quote in extract_quotes(item)
        ]

    if isinstance(value, str):
        # Extract the content of each detected quotation.
        return [
            match.group(1)
            for match in QUOTE.finditer(value)
        ]

    return []

    
def get_source_text(chunks):
    """Combine generation documents and their metadata into source text."""
    return "\n".join(
        _flatten(chunk)
        for chunk in chunks
        if isinstance(chunk, dict)
    )


def get_retrieved_job_ids(chunks):
    """Collect valid job IDs from generation document metadata."""
    ids = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        metadata = chunk.get("metadata", {})
        if isinstance(metadata, dict):
            job_id = metadata.get("job_id")
            if job_id is not None:
                ids.add(str(job_id).casefold())
    
    return ids


def get_assert(output, context):
    """
    Validate URLs, job IDs, quotations, and document references
    against the full RAG generation context.

    Returns a Promptfoo PASS/FAIL result with detected issues.
    Does not evaluate semantic groundedness.
    """
    
    # ---------------------------------------------------------
    # 1. Retrieve provider metadata.
    # ---------------------------------------------------------
    meta = _metadata(context)

    # Fail closed when the required provider metadata is missing.
    # Without source metadata, attribution cannot be verified.
    if meta is None:
        return {'pass': False, 'score': 0, 'reason': 'Missing provider metadata.retrieved_chunks; cannot verify attribution'}

    # ---------------------------------------------------------
    # 2. Retrieve the actual LLM generation context.
    # ---------------------------------------------------------
    
    # FAISS returns relevant chunks, but prepare_context()
    # reconstructs full job descriptions using their job IDs.
    #
    # The generator receives these full descriptions.
    # Therefore, attribution must be checked against
    # generation_context rather than retrieved_chunks.
    generation_context = meta.get("generation_context")

    if not generation_context:
        return {
            "pass": False,
            "score": 0,
            "reason": "Missing generation_context"
        }

    # Flatten all generation documents into a searchable string.
    source = get_source_text(generation_context)

    if not source.strip():
        return {'pass': False, 'score': 0, 'reason': 'Retrieved context is empty; cannot verify attribution'}

    # ---------------------------------------------------------
    # 3. Prepare the generated answer and source.
    # ---------------------------------------------------------
    
    # Support both plain-text and structured model responses.
    answer = _flatten(output)
    
    # Collect all detected attribution violations.
    issues = []

    # Normalize source text once to avoid repeated processing.
    source_normalized = _normalize(source)

    # Exclude quotations already present in the user's query.
    query = context.get("vars", {}).get("query", "")
    
    
    query_normalized = _normalize(query)

    # ---------------------------------------------------------
    # 4. Parse JSON output before extracting quotations.
    # ---------------------------------------------------------

    try:
        parsed = json.loads(output) if isinstance(output, str) else output
    except (json.JSONDecodeError, TypeError):
        parsed = None

    if isinstance(parsed, (dict, list)):
        # For valid JSON, inspect string values recursively.
        # Avoid interpreting quotation marks around JSON keys
        # as explicit source quotations.
        quotes = extract_quotes(parsed)
    else:
        # Fall back to scanning the raw answer as plain text.
        quotes = extract_quotes(answer)

    # ---------------------------------------------------------
    # 5. Validate URLs.
    # ---------------------------------------------------------
    
    # Check that referenced URLs exist in the source.
    for match in URL.finditer(answer):
        url = _url(match.group())
        if url.casefold() not in source.casefold():
            issues.append(f'URL not found in retrieved context: {url}')

    # ---------------------------------------------------------
    # 6. Validate job IDs.
    # ---------------------------------------------------------

    # Build the allowed ID set from document metadata, not from
    # arbitrary text appearing in the job descriptions.
    retrieved_job_ids = get_retrieved_job_ids(generation_context)

    for match in JOB_ID.finditer(answer):
        identifier = match.group()
        
        # Strip human-readable prefixes such as:
        # "Job ID:", "Req #", or "Requisition ID:"
        #
        # Keep only the identifier to compare with metadata.job_id.
        identifier = re.sub(
            r'^(?:job|requisition|req)(?:[\s_-]*id)?\s*[:#]\s*',
            '',
            identifier,
            flags=re.I
        )
        if identifier.casefold() not in retrieved_job_ids:
            issues.append(
                f'Job ID not found in retrieved metadata: {identifier}'
            )

    # ---------------------------------------------------------
    # 7. Validate verbatim quotations.
    # ---------------------------------------------------------

    # Use a set to avoid reporting the same unsupported quote
    # multiple times within one generated answer.
    for quote in set(quotes):
        normalized_quote = _normalize(quote).rstrip(".,;:!?")

        # A quotation is accepted if it occurs in:
        # - the source context, or
        # - the original user query.
        #
        # Otherwise, it is flagged as a non-verbatim quotation.
        if (
            normalized_quote not in source_normalized
            and normalized_quote not in query_normalized
        ):
            issues.append(
                f'Non-verbatim quotation: {quote[:100]}'
            )

    # ---------------------------------------------------------
    # 8. Validate document location references.
    # ---------------------------------------------------------

    # Detect unsupported page, section, clause, or line references.
    for match in LOCATION.finditer(answer):
        location = match.group()
        if _normalize(location) not in source_normalized:
            issues.append(f'Unverifiable document location: {location}')

    # ---------------------------------------------------------
    # 9. Return the Promptfoo assertion result.
    # ---------------------------------------------------------

    if issues:
        # Any detected unsupported reference fails the assertion.
        #
        # Limit the returned diagnostic details to 10 issues
        # to keep Promptfoo reports readable.
        return {'pass': False, 'score': 0, 'reason': '; '.join(issues[:10])}

    # PASS means that no unsupported explicit citations were
    # detected by the implemented regex and matching rules.
    return {
        'pass': True, 
        'score': 1, 
        'reason': 'No unsupported explicit citations detected (semantic claims not checked)'
        }