import uuid
from decimal import Decimal
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.models import ChatMessage
from app.schemas import AgentStep, ChatRequest
from app.services import agent as agent_module
from app.services.agent import (
    NOT_FOUND_ANSWER,
    AgentDeps,
    check_exact_phrase_tool,
    read_document_section_tool,
    run_agent,
    search_documents_tool,
)
from app.services.evidence import CalculationOperand, CalculationReference, EvidenceError, EvidenceLedger
from app.services.retrieval import RetrievalService

ORG = uuid.uuid4()
PROJECT = uuid.uuid4()
DOC_A = uuid.uuid4()
DOC_B = uuid.uuid4()


def chunk(content: str, document_id=DOC_A, filename="handbook.pdf", index=0) -> dict:
    """A retrieval result, shaped the way RetrievalService.search returns them."""
    return {
        "chunk_id": uuid.uuid4(),
        "document_id": document_id,
        "filename": filename,
        "page_number": 3,
        "chunk_index": index,
        "content": content,
        "score": 0.8,
        "meta_data": {},
    }


def make_deps(top_k: int = 5) -> AgentDeps:
    return AgentDeps(db=None, org_id=ORG, documents_repository_id=PROJECT, top_k=top_k)


@pytest.fixture
def fake_search(monkeypatch):
    """Replace RetrievalService.search with a scripted fake."""
    state = {"script": {}, "calls": []}

    async def search(**kwargs):
        state["calls"].append(kwargs)
        return list(state["script"].get(kwargs["query"], []))

    monkeypatch.setattr(RetrievalService, "search", staticmethod(search))
    return state


@pytest.fixture
def keyless(monkeypatch):
    """No API key -> run_agent must take its demo fallback."""
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")


class TestSchemas:
    def test_mode_defaults_to_rag(self):
        """Old clients send no mode and must keep getting the fixed pipeline."""
        assert ChatRequest(message="hi").mode == "rag"

    def test_agent_mode_accepted(self):
        assert ChatRequest(message="hi", mode="agent").mode == "agent"

    @pytest.mark.parametrize("bad", ["Agent", "deep", "", "RAG"])
    def test_other_modes_rejected(self, bad):
        with pytest.raises(ValidationError):
            ChatRequest(message="hi", mode=bad)

    def test_agent_step_shape(self):
        step = AgentStep(tool="search_documents", args={"query": "x"}, summary="ok")
        assert step.model_dump() == {
            "tool": "search_documents",
            "args": {"query": "x"},
            "summary": "ok",
        }


class TestCitationRegistry:
    def test_numbers_are_global_and_first_seen(self):
        deps = make_deps()
        a, b, c = chunk("a"), chunk("b"), chunk("c")

        assert deps.register([a, b]) == [1, 2]
        assert deps.register([b, c]) == [2, 3]

    def test_duplicate_keeps_first_number_and_is_stored_once(self):
        deps = make_deps()
        a = chunk("a")
        deps.register([a])
        deps.register([a, a])

        chunks = deps.citation_chunks()
        assert len(chunks) == 1
        assert chunks[0]["number"] == 1

    def test_citation_chunks_in_number_order(self):
        deps = make_deps()
        first, second, third = chunk("1"), chunk("2"), chunk("3")
        deps.register([first])
        deps.register([second, first, third])

        out = deps.citation_chunks()
        assert [c["number"] for c in out] == [1, 2, 3]
        assert [c["content"] for c in out] == ["1", "2", "3"]


class TestSearchTool:
    async def test_excerpts_carry_global_numbers(self, fake_search):
        shared = chunk("shared text")
        fake_search["script"] = {
            "leave": [chunk("leave text"), shared],
            "sick": [shared, chunk("sick text", document_id=DOC_B, filename="b.pdf")],
        }
        deps = make_deps()

        first = await search_documents_tool(deps, "leave")
        second = await search_documents_tool(deps, "sick")

        assert "EXCERPT [1]" in first and "EXCERPT [2]" in first
        assert "EXCERPT [2]" in second and "EXCERPT [3]" in second
        assert "shared text" in first and "shared text" not in second
        assert "EXCERPT [4]" not in second
        assert len(deps.citation_chunks()) == 3

    async def test_scoped_to_org_and_documents_repository(self, fake_search):
        deps = make_deps(top_k=7)
        await search_documents_tool(deps, "anything", document_id=str(DOC_A))

        call = fake_search["calls"][0]
        assert call["org_id"] == ORG
        assert call["documents_repository_id"] == PROJECT
        assert call["document_id"] == DOC_A
        assert call["top_k"] == 7

    async def test_records_a_step(self, fake_search):
        fake_search["script"] = {
            "q": [chunk("x"), chunk("y", document_id=DOC_B)],
        }
        deps = make_deps()
        await search_documents_tool(deps, "q")

        assert deps.steps == [
            {
                "tool": "search_documents",
                "args": {"query": "q"},
                "summary": "Found 2 excerpts from 2 documents",
            }
        ]

    async def test_no_results_is_a_message_not_an_error(self, fake_search):
        deps = make_deps()
        text = await search_documents_tool(deps, "nothing matches")
        assert "No matching excerpts" in text
        assert deps.steps[0]["summary"] == "No matching excerpts"

    async def test_invalid_document_id_never_reaches_retrieval(self, fake_search):
        deps = make_deps()
        text = await search_documents_tool(deps, "q", document_id="not-a-uuid")

        assert "not a valid document id" in text
        assert fake_search["calls"] == []


class TestReadSectionTool:
    async def test_invalid_id_returns_readable_message(self):
        deps = make_deps()
        text = await read_document_section_tool(deps, "handbook.pdf")
        assert "not a valid document id" in text
        assert deps.steps[0]["tool"] == "read_document_section"

    async def test_count_is_capped(self):
        deps = make_deps()
        await read_document_section_tool(deps, "bad", start_chunk=-4, count=500)
        args = deps.steps[0]["args"]
        assert args["count"] == agent_module.MAX_SECTION_CHUNKS
        assert args["start_chunk"] == 0

    async def test_search_and_read_share_passage_budget(self, fake_search, monkeypatch):
        deps = make_deps(top_k=2)
        deps.max_passages = 3
        shared = chunk("repeated passage")
        fake_search["script"] = {"q": [shared, chunk("second passage")]}
        read_calls = []

        async def read(db, org_id, repository_id, document_id, document_ids, start, count):
            read_calls.append((org_id, repository_id, document_id, document_ids, count))
            return SimpleNamespace(status="completed", filename="handbook.pdf"), [shared]

        monkeypatch.setattr(RetrievalService, "read_document_section", staticmethod(read))
        deps.document_ids = [DOC_A]
        await search_documents_tool(deps, "q")
        section = await read_document_section_tool(deps, str(DOC_A), count=10)
        blocked = await search_documents_tool(deps, "another query")

        assert read_calls == [(ORG, PROJECT, DOC_A, [DOC_A], 1)]
        assert "EXCERPT [1]" in section
        assert len(deps.citation_chunks()) == 2
        assert deps.passages_seen == 3
        assert blocked == agent_module.PASSAGE_BUDGET_MESSAGE
        assert len(fake_search["calls"]) == 1


class TestEvidenceLedger:
    def test_scope_section_label_does_not_require_a_citation(self):
        evidence = EvidenceLedger()
        evidence.register([chunk("1926 earnings: 100")])
        evidence.check_answer("**Scope.**\n\n| Year | Earnings |\n|---|---|\n| 1926 | 100 [1] |")
        assert len(evidence.checked_claims) == 1

    def test_report_abbreviations_preserve_the_citation_for_the_whole_sentence(self):
        evidence = EvidenceLedger()
        evidence.register([chunk("1926 Annual Report of the Federal Reserve Bank of St. Louis")])
        report = evidence.chunks[1]
        report["page_number"] = 18
        evidence.check_answer(
            "**Scope.** The 1926 report of the Federal Reserve Bank of St. Louis, PDF p. 18 [1]."
        )
        assert len(evidence.checked_claims) == 1

    def test_quoted_printer_initials_do_not_split_a_cited_claim(self):
        evidence = EvidenceLedger()
        evidence.register([chunk('The card carries the printer line "L. B. OF C."')])
        evidence.check_answer('The card carries the printer line "L. B. OF C." [1].')
        assert len(evidence.checked_claims) == 1

    def test_inventory_scope_is_replaced_with_actual_run_metadata(self):
        evidence = EvidenceLedger(listed_file_count=50, listing_truncated=True)
        evidence.register([chunk("Education publications")])
        draft = (
            "Three documents of this type are present in the uploaded files "
            "(the repository lists 50 files in total):\n\nEducation publications [1].\n\n"
            "The list reflects only the passages retrieved in this search and is not an exhaustive inventory of every publication."
        )
        answer, replaced = evidence.normalize_coverage(draft)
        assert replaced and answer == "Education publications [1]."
        evidence.check_answer(answer)
        assert "1 cited document(s)" in evidence.coverage_note(answer)
        assert "first 50 files" in evidence.coverage_note(answer)
        with pytest.raises(EvidenceError, match="Uncited claim"):
            evidence.check_answer("The repository contains 3 education publications. Education publications [1].")

    def test_exact_phrase_search_does_not_claim_repository_wide_absence(self):
        evidence = EvidenceLedger()
        evidence.register([chunk('The notice says "NOTICE TO BORROW" under the heading.')])
        draft = (
            'No document in the uploaded files uses the exact phrase "Notice of Borrow." '
            'The matching term found is "NOTICE TO BORROW" [1].'
        )
        answer, replaced = evidence.normalize_coverage(draft)
        assert replaced
        assert "No document in the uploaded files" not in answer
        assert 'The matching term found is "NOTICE TO BORROW" [1].' in answer
        evidence.check_answer(answer)
        assert len(evidence.checked_claims) == 1

    def test_exact_phrase_absence_is_removed_without_losing_cited_followup(self):
        evidence = EvidenceLedger()
        evidence.register([chunk('The notice says "NOTICE TO BORROW" under the heading.')])
        draft = (
            'No document in the uploaded files uses the exact phrase "Notice of Borrow." '
            'The matching term found is "NOTICE TO BORROW" [1]. It appears under that heading [1].'
        )
        answer, replaced = evidence.normalize_coverage(draft)
        assert replaced
        evidence.check_answer(answer)
        assert len(evidence.checked_claims) == 2

    def test_exact_absence_claim_requires_a_complete_matching_scan(self):
        evidence = EvidenceLedger()
        claim = (
            'No case-insensitive exact occurrence of “Notice of Borrow” was found in the extracted text '
            'of all 2 completed documents in scope.'
        )
        with pytest.raises(EvidenceError, match="needs a citation"):
            evidence.check_answer(claim)
        evidence.exact_phrase_checks["notice of borrow"] = {
            "complete": True, "document_count": 2, "hits": []
        }
        evidence.check_answer(claim)
        assert evidence.checked_claims == [(claim, frozenset())]
        with pytest.raises(EvidenceError, match="needs a citation"):
            evidence.check_answer(claim.replace("all 2", "all 3"))


class TestExactPhraseSearch:
    @pytest.mark.asyncio
    async def test_repository_scan_finds_phrase_across_chunk_boundary(self):
        document = SimpleNamespace(id=DOC_A, status="completed", filename="notice.pdf")
        first = SimpleNamespace(
            id=uuid.uuid4(), document_id=DOC_A, content="Use the Notice of", chunk_index=0, page_number=1,
            meta_data={},
        )
        second = SimpleNamespace(
            id=uuid.uuid4(), document_id=DOC_A, content="Borrow section for requests.", chunk_index=1,
            page_number=2, meta_data={},
        )

        class Result:
            def all(self):
                return [(document, first), (document, second)]

        class DB:
            async def execute(self, _statement):
                return Result()

        result = await RetrievalService.find_exact_phrase(DB(), "notice of borrow", ORG, PROJECT)
        assert result["complete"] is True
        assert result["document_count"] == 1
        assert [hit["chunk_id"] for hit in result["hits"]] == [first.id, second.id]

    @pytest.mark.asyncio
    async def test_chunk_index_gap_prevents_a_conclusive_negative(self):
        document = SimpleNamespace(id=DOC_A, status="completed", filename="notice.pdf")
        first = SimpleNamespace(
            id=uuid.uuid4(), document_id=DOC_A, content="Use the Notice of", chunk_index=0, page_number=1,
            meta_data={},
        )
        later = SimpleNamespace(
            id=uuid.uuid4(), document_id=DOC_A, content="Borrow section for requests.", chunk_index=2,
            page_number=3, meta_data={},
        )

        class Result:
            def all(self):
                return [(document, first), (document, later)]

        class DB:
            async def execute(self, _statement):
                return Result()

        result = await RetrievalService.find_exact_phrase(DB(), "notice of borrow", ORG, PROJECT)
        assert result["complete"] is False
        assert result["indexes_complete"] is False
        assert result["hits"] == []

    @pytest.mark.asyncio
    async def test_exact_scan_negative_result_is_recorded_and_checkable(self, monkeypatch):
        async def no_match(**_kwargs):
            return {"complete": True, "document_count": 2, "scanned_document_count": 2, "hits": []}

        monkeypatch.setattr(RetrievalService, "find_exact_phrase", staticmethod(no_match))
        deps = make_deps()
        result = await check_exact_phrase_tool(deps, "Notice of Borrow")
        assert "No case-insensitive exact occurrence" in result
        assert deps.steps[-1]["tool"] == "check_exact_phrase"
        deps.evidence.check_answer(
            'No case-insensitive exact occurrence of “Notice of Borrow” was found in the extracted text '
            'of all 2 completed documents in scope.'
        )

    @pytest.mark.asyncio
    async def test_incomplete_exact_scan_cannot_support_repository_wide_absence(self, monkeypatch):
        async def pending_document(**_kwargs):
            return {"complete": False, "document_count": 3, "scanned_document_count": 2, "hits": []}

        monkeypatch.setattr(RetrievalService, "find_exact_phrase", staticmethod(pending_document))
        deps = make_deps()
        result = await check_exact_phrase_tool(deps, "Notice of Borrow")
        assert "scan is incomplete" in result
        assert not deps.evidence.exact_phrase_checks
        with pytest.raises(EvidenceError, match="needs a citation"):
            deps.evidence.check_answer(
                'No case-insensitive exact occurrence of “Notice of Borrow” was found in the extracted text '
                'of all 3 completed documents in scope.'
            )

    def test_inventory_rows_validate_page_counts_and_file_years_from_listing(self):
        filename = "14_Monthly_record_November_1913.pdf"
        evidence = EvidenceLedger(listed_documents={DOC_A: {"filename": filename, "page_count": 32}})
        evidence.register([chunk("MONTHLY RECORD OF CURRENT EDUCATIONAL PUBLICATIONS", filename=filename)])
        report = ("| File | Title / issue | PDF pages |\n|---|---|---|\n"
                  f"| `{filename}` | Monthly record, 1913 [1] | 32 |")
        evidence.check_answer(report)
        with pytest.raises(EvidenceError, match="33"):
            evidence.check_answer(report.replace("| 32 |", "| 33 |"))
        with pytest.raises(EvidenceError, match="1914"):
            evidence.check_answer(report.replace("1913 [1]", "1914 [1]"))
        with pytest.raises(EvidenceError, match="32"):
            evidence.check_answer(f"The earnings in {filename} were 32 [1].")

    def test_missing_data_notice_does_not_require_a_content_citation(self):
        evidence = EvidenceLedger()
        evidence.register([chunk("Education publications")])
        evidence.check_answer("Education publications [1].\n\nPage counts for these files are unavailable from the retrieved text.")
        assert len(evidence.checked_claims) == 1

    def test_recovery_retains_valid_table_rows_and_leaves_unsupported_claims_out(self):
        evidence = EvidenceLedger()
        evidence.register([chunk("1926 earnings: 100"), chunk("1927 earnings: 200")])
        draft = (
            "Scope.\n\n| Year | Earnings |\n|---|---|\n"
            "| 1926 | 100 [1] |\n| 1927 | 201 [2] |\n\n"
            "Earnings in 1927 were 200 [2]. Another amount was 300."
        )
        result = evidence.recover_answer(draft)
        assert result is not None
        assert "| 1926 | 100 [1] |" in result
        assert "Earnings in 1927 were 200 [2]." in result
        assert "201" not in result and "300" not in result
        evidence.check_answer(result)

    def test_recovery_preserves_supported_cells_under_a_table_heading(self):
        evidence = EvidenceLedger()
        evidence.register([chunk("1926 earnings 100 expenses 80")])
        draft = "## Results\n| Year | Earnings | Expenses |\n|---|---|---|\n| 1926 | 100 [1] | 81 [1] |"
        result = evidence.recover_answer(draft)
        assert result is not None
        assert "| 1926 | 100 [1] | Unavailable |" in result
        evidence.check_answer(result)

    def test_calculations_require_exact_quoted_operands_and_all_citations(self):
        evidence = EvidenceLedger()
        evidence.register([chunk("Amount: 0.10"), chunk("Amount: 0.20")])
        operands = [
            CalculationOperand(citation=1, quote="Amount: 0.10", value="0.10"),
            CalculationOperand(citation=2, quote="Amount: 0.20", value="0.20"),
        ]
        result = evidence.calculate("sum", operands, 2)
        assert result.value == Decimal("0.30")
        assert result.citations == {1, 2}
        evidence.check_answer("The combined amount is 0.30 [1, 2].")
        with pytest.raises(EvidenceError, match="not in the cited evidence"):
            evidence.check_answer("The combined amount is 0.30 [1].")
        with pytest.raises(EvidenceError, match="not in the cited evidence"):
            evidence.check_answer("The combined amount is 0.31 [1, 2].")
        with pytest.raises(EvidenceError, match="operand value is absent"):
            evidence.calculate("sum", [operands[0], operands[1].model_copy(update={"value": "0.50"})], 2)
        with pytest.raises(EvidenceError, match="quote does not appear"):
            evidence.calculate("sum", [operands[0], operands[1].model_copy(update={"quote": "Amount: 0.50"})], 2)
        assert len(evidence.calculations) == 1

    def test_unknown_citations_and_unbacked_charts_are_rejected(self):
        evidence = EvidenceLedger()
        evidence.register([chunk("Amount: 1,200.50")])
        evidence.verify_quote(1, "Amount:   1,200.50")
        with pytest.raises(EvidenceError, match="not been retrieved"):
            evidence.verify_quote(99, "Amount: 1,200.50")
        evidence.check_answer("The amount is 1200.50 [1].")
        with pytest.raises(EvidenceError, match="Unknown citation"):
            evidence.check_answer("The amount is 1200.50 [99].")
        with pytest.raises(EvidenceError, match="chart value"):
            evidence.check_answer('The amount is 1200.50 [1].\n```chart\n{"series":[{"values":[1234]}]}\n```')

    def test_division_by_zero_does_not_register_a_result(self):
        evidence = EvidenceLedger()
        evidence.register([chunk("Amount: 100; count: 0")])
        operands = [
            CalculationOperand(citation=1, quote="Amount: 100", value="100"),
            CalculationOperand(citation=1, quote="count: 0", value="0"),
        ]
        with pytest.raises(EvidenceError, match="divide by zero"):
            evidence.calculate("divide", operands, 2)
        assert not evidence.calculations and not evidence.findings

    def test_an_operand_cannot_quote_only_part_of_a_source_number(self):
        evidence = EvidenceLedger()
        evidence.register([chunk("Subtotal: 1000, Tax: 10")])
        operands = [
            CalculationOperand(citation=1, quote="Subtotal: 100", value="100"),
            CalculationOperand(citation=1, quote="Tax: 10", value="10"),
        ]
        with pytest.raises(EvidenceError, match="operand value is absent"):
            evidence.calculate("sum", operands, 2)

    def test_chained_calculation_retains_all_source_citations(self):
        evidence = EvidenceLedger()
        evidence.register([chunk("Subtotal: 100"), chunk("Tax rate: 18%")])
        subtotal = CalculationOperand(citation=1, quote="Subtotal: 100", value="100")
        rate = CalculationOperand(citation=2, quote="Tax rate: 18%", value="18")
        tax = evidence.calculate("percent_of", [subtotal, rate], 2)
        total = evidence.calculate("sum", [subtotal, CalculationReference(calculation_id=tax.id)], 2)
        assert tax.value == 18 and total.value == 118
        assert total.citations == {1, 2}
        evidence.check_answer("Including tax, total is 118 [1, 2].")
        with pytest.raises(EvidenceError, match="not been verified"):
            evidence.calculate("sum", [subtotal, CalculationReference(calculation_id=99)], 2)

    def test_year_over_year_calculation_batches_all_adjacent_year_pairs(self):
        evidence = EvidenceLedger()
        evidence.register([
            chunk("1926 earnings: 100"), chunk("1927 earnings: 120"),
            chunk("1928 earnings: 90"), chunk("1929 earnings: 135"),
            chunk("1930 earnings: 150"), chunk("1926 earnings: 0"),
        ])
        results = evidence.calculate_year_over_year([
            CalculationOperand(citation=number, quote=f"{year} earnings: {value}", value=str(value))
            for number, (year, value) in enumerate(zip(range(1926, 1931), [100, 120, 90, 135, 150], strict=True), 1)
        ], 2)
        assert [result.text for result in results] == ["20.00", "-25.00", "50.00", "11.11"]
        assert [result.id for result in results] == [1, 2, 3, 4]
        assert [result.citations for result in results] == [{1, 2}, {2, 3}, {3, 4}, {4, 5}]
        with pytest.raises(EvidenceError, match="zero prior-year"):
            evidence.calculate_year_over_year([
                CalculationOperand(citation=6, quote="1926 earnings: 0", value="0"),
                CalculationOperand(citation=2, quote="1927 earnings: 120", value="120"),
            ], 2)


class TestKeylessFallback:
    async def test_demo_answer_with_real_step_and_citations(self, keyless, fake_search):
        fake_search["script"] = {"How much leave?": [chunk("25 days of leave.")]}

        result = await run_agent(
            db=None, question="How much leave?", org_id=ORG, documents_repository_id=PROJECT
        )

        assert result["model"] == "mock"
        assert "Demo mode" in result["answer"]
        assert result["tokens_used"] == 0
        assert [s["tool"] for s in result["steps"]] == ["search_documents"]
        assert result["citations_chunks"][0]["number"] == 1
        assert set(result) == {
            "answer", "tokens_used", "prompt_tokens", "completion_tokens",
            "latency", "model", "citations_chunks", "steps",
        }

    async def test_nothing_found_uses_exact_fallback_sentence(self, keyless, fake_search):
        result = await run_agent(
            db=None, question="unanswerable", org_id=ORG, documents_repository_id=PROJECT
        )
        assert result["answer"] == NOT_FOUND_ANSWER
        assert result["citations_chunks"] == []

    async def test_mock_provider_also_falls_back(self, monkeypatch, fake_search):
        monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_present")
        monkeypatch.setattr(settings, "LLM_PROVIDER", "mock")
        result = await run_agent(db=None, question="q", org_id=ORG, documents_repository_id=PROJECT)
        assert result["model"] == "mock"

    async def test_top_k_defaults_from_settings(self, keyless, fake_search):
        await run_agent(db=None, question="q", org_id=ORG, documents_repository_id=PROJECT)
        assert fake_search["calls"][0]["top_k"] == settings.RETRIEVAL_TOP_K


class TestHistoryConversion:
    def test_roles_map_to_request_and_response(self):
        messages_mod = pytest.importorskip("pydantic_ai.messages")
        history = [
            {"role": "user", "content": "first q"},
            {"role": "assistant", "content": "first a"},
        ]
        out = agent_module.to_model_messages(history, "new question")

        assert isinstance(out[0], messages_mod.ModelRequest)
        assert out[0].parts[0].content == "first q"
        assert isinstance(out[1], messages_mod.ModelResponse)
        assert out[1].parts[0].content == "first a"

    def test_current_question_is_not_duplicated(self):
        pytest.importorskip("pydantic_ai")
        history = [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "now?"},
        ]
        out = agent_module.to_model_messages(history, "now?")
        assert len(out) == 2

    def test_keeps_last_six_starting_with_user(self):
        pytest.importorskip("pydantic_ai")
        history = []
        for i in range(5):
            history += [
                {"role": "user", "content": f"q{i}"},
                {"role": "assistant", "content": f"a{i}"},
            ]
        out = agent_module.to_model_messages(history, "new")

        assert len(out) == 6
        assert out[0].parts[0].content == "q2"

    def test_leading_assistant_turn_dropped(self):
        pytest.importorskip("pydantic_ai")
        history = [
            {"role": "assistant", "content": "orphan"},
            {"role": "user", "content": "q"},
        ]
        out = agent_module.to_model_messages(history, "new")
        assert len(out) == 1
        assert out[0].parts[0].content == "q"

    def test_empty_history(self):
        pytest.importorskip("pydantic_ai")
        assert agent_module.to_model_messages(None, "q") == []


def _scripted_model(queries, final_text):
    """A FunctionModel that issues one search_documents call per query, then"""
    models_function = pytest.importorskip("pydantic_ai.models.function")
    messages_mod = pytest.importorskip("pydantic_ai.messages")

    def respond(messages, info):
        returned = sum(
            1
            for message in messages
            for part in getattr(message, "parts", [])
            if isinstance(part, messages_mod.ToolReturnPart)
        )
        if returned < len(queries):
            return messages_mod.ModelResponse(
                parts=[
                    messages_mod.ToolCallPart(
                        tool_name="search_documents",
                        args={"query": queries[returned]},
                        tool_call_id=f"call-{returned}",
                    )
                ]
            )
        return messages_mod.ModelResponse(parts=[messages_mod.TextPart(content=final_text)])

    return models_function.FunctionModel(respond)


class TestAgentRun:
    @pytest.mark.parametrize("intro", [
        "Three documents of this type are present in the uploaded files (the repository lists 50 files in total):",
        'The repository contains three Bureau of Education serial issues that are "current educational publications" lists.',
        "The repository holds three listed issues of the Bureau of Education's current-educational-publications record: the 1921 issue [1].",
        "Three uploaded files are issues of the Bureau of Education's current-educational-publications record (retrieved via search):",
        "Three files in the repository are issues of the Bureau of Education's current-educational-publications record:",
        "Two publications in the repository carry this title, both compiled by the U.S. Bureau of Education:",
    ])
    async def test_model_inventory_intro_does_not_trigger_partial_answer(self, fake_search, monkeypatch, intro):
        messages = pytest.importorskip("pydantic_ai.messages")
        models = pytest.importorskip("pydantic_ai.models.function")

        async def listing(*_args):
            return [SimpleNamespace(filename=f"file-{index}.pdf", id=uuid.uuid4(), file_type="pdf",
                                    status="completed", meta_data={}) for index in range(50)]

        monkeypatch.setattr(RetrievalService, "list_documents", staticmethod(listing))
        fake_search["script"] = {"publications": [chunk("Education publications")]}

        def respond(history, _info):
            returned = [part for message in history for part in message.parts
                        if isinstance(part, messages.ToolReturnPart)]
            if not returned:
                return messages.ModelResponse(parts=[messages.ToolCallPart(tool_name="list_documents", args={})])
            if len(returned) == 1:
                return messages.ModelResponse(parts=[messages.ToolCallPart(
                    tool_name="search_documents", args={"query": "publications"})])
            return messages.ModelResponse(parts=[messages.TextPart(content=f"{intro}\n\nEducation publications [1].")])

        result = await run_agent(db=None, question="List all education publications", org_id=ORG,
                                 documents_repository_id=PROJECT, model=models.FunctionModel(respond))
        assert result["model"] != "error" and "Partial answer" not in result["answer"]
        assert "Education publications [1]." in result["answer"]
        assert "The inventory listed 50 files in scope." in result["answer"]
        assert "1 cited document(s)" in result["answer"]
        assert not any("failed" in step["summary"] for step in result["steps"])

    async def test_multi_search_answer_and_citations(self, fake_search, monkeypatch):
        pytest.importorskip("pydantic_ai")
        monkeypatch.setattr(settings, "AGENT_MAX_STEPS", 6)

        shared = chunk("shared")
        fake_search["script"] = {
            "policy A": [chunk("A says 20 days"), shared],
            "policy B": [shared, chunk("B says 25 days", document_id=DOC_B)],
        }
        model = _scripted_model(["policy A", "policy B"], "A is 20 [1], B is 25 [3].")

        result = await run_agent(
            db=None,
            question="Compare A and B",
            org_id=ORG,
            documents_repository_id=PROJECT,
            history=[{"role": "user", "content": "Compare A and B"}],
            model=model,
        )

        assert result["answer"] == "A is 20 [1], B is 25 [3]."
        assert [s["args"]["query"] for s in result["steps"] if s["tool"] == "search_documents"] == ["policy A", "policy B"]
        assert result["steps"][-1]["tool"] == "check_answer"
        numbered = {c["number"]: c["content"] for c in result["citations_chunks"]}
        assert numbered == {1: "A says 20 days", 2: "shared", 3: "B says 25 days"}
        assert result["model"] not in ("mock", "error")

    async def test_tool_results_seen_by_model_are_numbered(self, fake_search):
        pytest.importorskip("pydantic_ai")
        messages_mod = pytest.importorskip("pydantic_ai.messages")
        models_function = pytest.importorskip("pydantic_ai.models.function")
        fake_search["script"] = {"q": [chunk("alpha"), chunk("beta")]}
        seen = []

        def respond(messages, info):
            returns = [
                part.content
                for message in messages
                for part in getattr(message, "parts", [])
                if isinstance(part, messages_mod.ToolReturnPart)
            ]
            if not returns:
                return messages_mod.ModelResponse(parts=[messages_mod.ToolCallPart(
                    tool_name="search_documents", args={"query": "q"}, tool_call_id="c1",
                )])
            seen.extend(returns)
            return messages_mod.ModelResponse(parts=[messages_mod.TextPart(content="ok [2]")])

        await run_agent(
            db=None, question="q", org_id=ORG, documents_repository_id=PROJECT,
            model=models_function.FunctionModel(respond),
        )
        assert "EXCERPT [1]" in seen[0] and "EXCERPT [2]" in seen[0]

    async def test_agent_checks_and_calculates_then_retries_an_unverified_answer(self, fake_search):
        messages = pytest.importorskip("pydantic_ai.messages")
        models = pytest.importorskip("pydantic_ai.models.function")
        fake_search["script"] = {"a": [chunk("Amount A: 10")], "b": [chunk("Amount B: 20", DOC_B)]}

        def respond(history, _info):
            parts = [part for message in history for part in message.parts]
            if any(isinstance(part, messages.RetryPromptPart) for part in parts):
                return messages.ModelResponse(parts=[messages.TextPart(content="Total: 30 [1, 2].")])
            returned = [part.tool_name for part in parts if isinstance(part, messages.ToolReturnPart)]
            if "calculate" in returned:
                return messages.ModelResponse(parts=[messages.TextPart(content="Total: 31 [1, 2].")])
            if returned:
                return messages.ModelResponse(parts=[
                    messages.ToolCallPart(tool_name="check_evidence", args={"citation": 1, "quote": "Amount A: 10"}),
                    messages.ToolCallPart(tool_name="calculate", args={"operation": "sum", "operands": [
                        {"citation": 1, "quote": "Amount A: 10", "value": "10"},
                        {"citation": 2, "quote": "Amount B: 20", "value": "20"},
                    ]}),
                ])
            return messages.ModelResponse(parts=[
                messages.ToolCallPart(tool_name="search_documents", args={"query": "a"}),
                messages.ToolCallPart(tool_name="search_documents", args={"query": "b"}),
            ])

        result = await run_agent(db=None, question="Total?", org_id=ORG, documents_repository_id=PROJECT,
                                 model=models.FunctionModel(respond))
        assert result["answer"] == "Total: 30 [1, 2]."
        assert result["tokens_used"] > 0
        assert [step["tool"] for step in result["steps"]] == [
            "search_documents", "search_documents", "check_evidence", "calculate", "check_answer", "check_answer",
        ]
        assert "failed" in result["steps"][-2]["summary"]

    async def test_tool_call_budget_rejects_oversized_batches(self, fake_search, monkeypatch):
        messages = pytest.importorskip("pydantic_ai.messages")
        models = pytest.importorskip("pydantic_ai.models.function")
        monkeypatch.setattr(settings, "AGENT_MAX_TOOL_CALLS", 1)
        model = models.FunctionModel(lambda m, i: messages.ModelResponse(parts=[
            messages.ToolCallPart(tool_name="search_documents", args={"query": "a"}),
            messages.ToolCallPart(tool_name="search_documents", args={"query": "b"}),
        ]))
        result = await run_agent(db=None, question="q", org_id=ORG, documents_repository_id=PROJECT, model=model)
        assert result["model"] == "error"
        assert not fake_search["calls"]

    async def test_step_limit_returns_error_but_keeps_sources(self, fake_search, monkeypatch):
        pytest.importorskip("pydantic_ai")
        monkeypatch.setattr(settings, "AGENT_MAX_STEPS", 2)
        fake_search["script"] = {f"q{i}": [chunk(f"text {i}")] for i in range(10)}

        model = _scripted_model([f"q{i}" for i in range(10)], "never reached")
        result = await run_agent(
            db=None, question="loop", org_id=ORG, documents_repository_id=PROJECT, model=model
        )

        assert result["model"] == "error"
        assert "could not finish" in result["answer"]
        assert result["steps"], "tool calls made before the limit must be kept"
        assert result["citations_chunks"]

    async def test_failed_answer_reports_last_evidence_check_and_review_coverage(self, fake_search, monkeypatch):
        pytest.importorskip("pydantic_ai")
        monkeypatch.setattr(settings, "AGENT_MAX_STEPS", 3)
        fake_search["script"] = {"policy": [chunk("Amount: 100") ]}
        model = _scripted_model(["policy"], "Amount: 101 [1].")

        result = await run_agent(db=None, question="Amount?", org_id=ORG,
                                 documents_repository_id=PROJECT, model=model)

        assert result["model"] == "error"
        assert "not in the cited evidence" in result["answer"]
        assert "searched 1 time(s)" in result["answer"]
        assert "passages in 1 document(s)" in result["answer"]
        assert "Answer check failed" in result["steps"][-1]["summary"]

    async def test_exhausted_correction_returns_checked_partial_report(self, fake_search, monkeypatch):
        pytest.importorskip("pydantic_ai")
        monkeypatch.setattr(settings, "AGENT_MAX_STEPS", 3)
        fake_search["script"] = {"policy": [chunk("Amount: 100")]}
        model = _scripted_model(["policy"], "Amount: 100 [1]. Other amount: 101 [1].")

        result = await run_agent(db=None, question="Amounts?", org_id=ORG,
                                 documents_repository_id=PROJECT, model=model)

        assert result["model"] != "error"
        assert "Partial answer" in result["answer"]
        assert "Amount: 100 [1]." in result["answer"]
        assert "101" not in result["answer"]

    async def test_recovery_uses_earlier_draft_if_correction_loses_supported_findings(self, fake_search, monkeypatch):
        messages = pytest.importorskip("pydantic_ai.messages")
        models = pytest.importorskip("pydantic_ai.models.function")
        monkeypatch.setattr(settings, "AGENT_MAX_STEPS", 3)
        fake_search["script"] = {"policy": [chunk("Amount: 100")]}

        def respond(history, _info):
            parts = [part for message in history for part in message.parts]
            if any(isinstance(part, messages.RetryPromptPart) for part in parts):
                return messages.ModelResponse(parts=[messages.TextPart(content="Amount: 101 [1].")])
            if any(isinstance(part, messages.ToolReturnPart) for part in parts):
                return messages.ModelResponse(parts=[messages.TextPart(content="Amount: 100 [1]. Another amount: 101 [1].")])
            return messages.ModelResponse(parts=[messages.ToolCallPart(tool_name="search_documents", args={"query": "policy"})])

        result = await run_agent(db=None, question="Amounts?", org_id=ORG,
                                 documents_repository_id=PROJECT, model=models.FunctionModel(respond))
        assert result["model"] != "error"
        assert "Amount: 100 [1]." in result["answer"]
        assert "101" not in result["answer"]

    async def test_agent_registers_search_read_and_evidence_tools(self):
        pytest.importorskip("pydantic_ai")
        test_module = pytest.importorskip("pydantic_ai.models.test")

        model = test_module.TestModel(call_tools=[], custom_output_text=NOT_FOUND_ANSWER)
        await agent_module.get_agent().run("hi", deps=make_deps(), model=model)

        names = {tool.name for tool in model.last_model_request_parameters.function_tools}
        assert names == {
            "search_documents", "list_documents", "read_document_section",
            "check_exact_phrase", "check_evidence", "calculate", "calculate_year_over_year",
        }


class FakeSession:
    """Just enough of an AsyncSession for ask_question."""

    def __init__(self):
        self.added = []
        self.committed = False

    def add(self, obj):
        self.added.append(obj)

    async def flush(self):
        pass

    async def commit(self):
        self.committed = True

    async def refresh(self, obj):
        import datetime

        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()
        if getattr(obj, "created_at", None) is None:
            obj.created_at = datetime.datetime.now(datetime.timezone.utc)


@pytest.fixture
def chat_client(monkeypatch):
    """An HTTP client for the real FastAPI app with auth, the DB session, the"""
    from types import SimpleNamespace

    from httpx import ASGITransport, AsyncClient

    from app.api import deps as api_deps
    from app.api.v1 import chat as chat_module
    from app.main import app

    session_id = uuid.uuid4()
    fake_db = FakeSession()
    user = SimpleNamespace(id=uuid.uuid4(), org_id=ORG, is_active=True)
    chat_session = SimpleNamespace(id=session_id, documents_repository_id=PROJECT, title="Existing")

    async def get_db():
        yield fake_db

    async def owned_session(db, sid, current_user):
        return chat_session

    async def no_history(db, sid, limit=6):
        return []

    agent_chunks = [
        {**chunk("Leave is 25 days."), "number": 3},
        {**chunk("Carry-over is 5 days.", document_id=DOC_B, filename="policy.pdf"), "number": 7},
    ]
    state = {"agent_calls": 0}

    async def fake_run_agent(**kwargs):
        state["agent_calls"] += 1
        return {
            "answer": "Leave is 25 days [3], with 5 carried over [7].",
            "tokens_used": 42,
            "latency": 0.1,
            "model": "test",
            "citations_chunks": agent_chunks,
            "steps": [{"tool": "search_documents", "args": {"query": "leave"},
                       "summary": "Found 2 excerpts from 2 documents"}],
        }

    async def fake_search(**kwargs):
        return [chunk("Leave is 25 days.")]

    async def fake_generate_answer(question, chunks, history):
        return {"answer": "Leave is 25 days [1].", "tokens_used": 10,
                "latency": 0.1, "model": "test"}

    monkeypatch.setattr(chat_module, "_get_owned_session", owned_session)
    monkeypatch.setattr(chat_module, "run_agent", fake_run_agent)
    monkeypatch.setattr(RetrievalService, "build_history", staticmethod(no_history))
    monkeypatch.setattr(RetrievalService, "search", staticmethod(fake_search))
    monkeypatch.setattr(chat_module.LLMService, "generate_answer", staticmethod(fake_generate_answer))
    app.dependency_overrides[api_deps.get_db] = get_db
    app.dependency_overrides[api_deps.get_current_active_user] = lambda: user

    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver")
    url = f"{settings.API_V1_STR}/chat/sessions/{session_id}/messages"
    yield SimpleNamespace(client=client, url=url, state=state, db=fake_db)
    app.dependency_overrides.clear()


class TestChatEndpointModes:
    async def test_agent_mode_uses_global_numbers_and_returns_steps(self, chat_client):
        async with chat_client.client as client:
            response = await client.post(
                chat_client.url, json={"message": "How much leave?", "mode": "agent"}
            )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["mode"] == "agent"
        assert [c["number"] for c in body["citations"]] == [3, 7]
        assert len(body["steps"]) == 1
        assert body["steps"][0]["tool"] == "search_documents"
        assert chat_client.state["agent_calls"] == 1
        assistant = next(
            obj for obj in chat_client.db.added
            if isinstance(obj, ChatMessage) and obj.role == "assistant"
        )
        assert [c["number"] for c in assistant.citations] == [3, 7]
        assert chat_client.db.committed

    async def test_rag_mode_is_default_with_no_steps(self, chat_client):
        async with chat_client.client as client:
            response = await client.post(chat_client.url, json={"message": "How much leave?"})

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["mode"] == "rag"
        assert body["steps"] == []
        assert [c["number"] for c in body["citations"]] == [1]
        assert chat_client.state["agent_calls"] == 0, "rag mode must not run the agent"


class TestToolDatabaseErrors:
    """A failed query inside a tool must roll back only that tool call (a"""

    async def test_search_db_error_is_a_message_inside_a_savepoint(self, monkeypatch):
        from sqlalchemy.exc import OperationalError

        events = []

        class Savepoint:
            async def __aenter__(self):
                events.append("savepoint")

            async def __aexit__(self, exc_type, exc, tb):
                events.append("rollback" if exc_type else "release")
                return False

        class Db:
            def begin_nested(self):
                return Savepoint()

        async def failing_search(**kwargs):
            raise OperationalError("SELECT ...", {}, Exception("statement timeout"))

        monkeypatch.setattr(RetrievalService, "search", staticmethod(failing_search))
        deps = AgentDeps(db=Db(), org_id=ORG, documents_repository_id=PROJECT, top_k=5)

        text = await search_documents_tool(deps, "leave")

        assert text == agent_module.DB_ERROR_MESSAGE
        assert events == ["savepoint", "rollback"]
        assert deps.steps[0]["summary"] == "Search failed (database error)"
        assert deps.citation_chunks() == []
