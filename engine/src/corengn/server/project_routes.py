"""Local daemon endpoints for model-independent project resolution."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, StringConstraints

from corengn.graph.service import GraphValidationError
from corengn.server.project_registry import ProjectRegistry


class ProjectRoot(BaseModel):
    root: Annotated[str, StringConstraints(min_length=1, max_length=4096)]


class RegisterProject(ProjectRoot):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


def build_project_router(registry: ProjectRegistry) -> APIRouter:
    router = APIRouter(prefix='/projects')

    @router.get('')
    def list_projects():
        return registry.list()

    @router.get('/resolve')
    def resolve_project(selector: Annotated[str, Query(min_length=1, max_length=4096)]):
        return registry.resolve(selector)

    @router.post('')
    def register_project(body: RegisterProject):
        try:
            return registry.register(body.root, body.name)
        except GraphValidationError as exc:
            raise HTTPException(exc.status_code, exc.detail) from exc

    @router.patch('/{project_id}/root')
    def move_project(project_id: str, body: ProjectRoot):
        try:
            return registry.move(project_id, body.root)
        except GraphValidationError as exc:
            raise HTTPException(exc.status_code, exc.detail) from exc

    return router
