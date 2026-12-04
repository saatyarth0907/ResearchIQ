"""Validate imported report structure, not factual correctness or RAG quality."""

from pydantic import BaseModel, Field


class Finding(BaseModel):
    statement: str = Field(min_length=1)
    evidence_ids: list[str]


class Report(BaseModel):
    title: str = Field(min_length=1)
    executive_summary: str
    findings: list[Finding]
    limitations: list[str]


class ReportArtifact(BaseModel):
    report: Report
    evaluation: dict = Field(default_factory=dict)
