"""Imports the document ingestion tasks so the worker can discover them."""
from app.tasks.ingestion import process_document_task, recover_stuck_documents_task

__all__ = ["process_document_task", "recover_stuck_documents_task"]
