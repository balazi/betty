import os

from google.api_core.client_options import ClientOptions
from google.cloud import discoveryengine_v1 as discoveryengine


def search(project_id: str, location: str, engine_id: str, query: str, page_size: int = 5) -> list[str]:
    """Queries a Vertex AI Search engine and returns snippet and answer text from the results.

    Based on the Vertex AI Search Python samples, with spell correction, query expansion,
    and extractive snippets turned on so that short or misspelled questions still match.
    """
    endpoint = "discoveryengine.googleapis.com" if location == "global" else f"{location}-discoveryengine.googleapis.com"
    client = discoveryengine.SearchServiceClient(client_options=ClientOptions(api_endpoint=endpoint))

    serving_config = (
        f"projects/{project_id}/locations/{location}/collections/default_collection"
        f"/engines/{engine_id}/servingConfigs/default_config"
    )
    request = discoveryengine.SearchRequest(
        serving_config=serving_config,
        query=query,
        page_size=page_size,
        query_expansion_spec=discoveryengine.SearchRequest.QueryExpansionSpec(
            condition=discoveryengine.SearchRequest.QueryExpansionSpec.Condition.AUTO,
        ),
        spell_correction_spec=discoveryengine.SearchRequest.SpellCorrectionSpec(
            mode=discoveryengine.SearchRequest.SpellCorrectionSpec.Mode.AUTO,
        ),
        content_search_spec=discoveryengine.SearchRequest.ContentSearchSpec(
            snippet_spec=discoveryengine.SearchRequest.ContentSearchSpec.SnippetSpec(return_snippet=True),
            extractive_content_spec=discoveryengine.SearchRequest.ContentSearchSpec.ExtractiveContentSpec(
                max_extractive_answer_count=1,
            ),
        ),
    )
    response = client.search(request)
    return _extract_text(response)


def _extract_text(response) -> list[str]:
    """Collects snippet and extractive answer text from each search result."""
    passages = []
    for result in response.results:
        data = result.document.derived_struct_data
        source = data.get("link", "")
        for snippet in data.get("snippets", []):
            text = snippet.get("snippet")
            if text:
                passages.append(f"{text}\nSource: {source}" if source else text)
        for answer in data.get("extractive_answers", []):
            text = answer.get("content")
            if text:
                passages.append(f"{text}\nSource: {source}" if source else text)
    return passages


def search_store_documents(query: str) -> list[str]:
    """Searches Betty's Bird Boutique store documents for store hours, location, history, and staff.

    Args:
        query: The customer's question about the store, such as "Thursday hours" or "Who is Betty?".

    Returns:
        Passages from the store documents that may answer the question, or a message if none match.
    """
    passages = search(
        project_id=os.environ.get("DATASTORE_PROJECT_ID", os.environ.get("GOOGLE_CLOUD_PROJECT", "")),
        location=os.environ.get("DATASTORE_LOCATION", "global"),
        engine_id=os.environ.get("DATASTORE_ENGINE_ID", ""),
        query=query,
    )
    return passages or ["No matching store information was found."]
