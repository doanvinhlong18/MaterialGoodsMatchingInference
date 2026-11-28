from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA = "joint-match.v1"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Product(StrictModel):
    name: str = Field(min_length=1, max_length=2048)
    unit: str | None = Field(default=None, max_length=256)


class Candidate(Product):
    id: str = Field(min_length=1, max_length=128)


class Group(StrictModel):
    query_id: str = Field(min_length=1, max_length=128)
    query: Product
    candidates: list[Candidate] = Field(min_length=5, max_length=5)

    @model_validator(mode="after")
    def distinct_candidates(self):
        if len({candidate.id for candidate in self.candidates}) != 5:
            raise ValueError("Five distinct candidate IDs are required")
        return self


class BatchRequest(StrictModel):
    schema_version: Literal["joint-match.v1"] = SCHEMA
    groups: list[Group] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def distinct_queries(self):
        if len({group.query_id for group in self.groups}) != len(self.groups):
            raise ValueError("Query IDs must be unique within the batch")
        return self
