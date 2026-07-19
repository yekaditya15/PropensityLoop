from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlmodel import select

from db import async_session_factory
from models.task import Task, TaskFamily

router = APIRouter(prefix="/tasks", tags=["tasks"])


class TaskCreateRequest(BaseModel):
    family: TaskFamily
    difficulty_tier: int
    prompt: str
    grading_spec: dict
    source: str


class TaskResponse(BaseModel):
    id: UUID
    family: TaskFamily
    difficulty_tier: int
    prompt: str
    source: str


@router.post("", response_model=TaskResponse)
async def create_task(body: TaskCreateRequest) -> Task:
    if not (1 <= body.difficulty_tier <= 3):
        raise HTTPException(status_code=422, detail="difficulty_tier must be 1, 2, or 3")
    task = Task(**body.model_dump())
    async with async_session_factory() as session:
        session.add(task)
        await session.commit()
        await session.refresh(task)
    return task


@router.get("", response_model=list[TaskResponse])
async def list_tasks(family: TaskFamily | None = None) -> list[Task]:
    async with async_session_factory() as session:
        query = select(Task)
        if family is not None:
            query = query.where(Task.family == family)
        result = await session.exec(query)
        return result.all()
