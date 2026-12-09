from pydantic import BaseModel, Field
from app.models.research import SearchResult, VerificationIssue

class AskRequest(BaseModel):
    prompt: str

class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)

class ResearchResponse(BaseModel):
    query: str
    report: str
    verified: bool
    revision_attempts: int
    issues: list[VerificationIssue]
    sources: list[SearchResult]
    warnings: list[str] = Field(default_factory=list)