"""FastAPI REST endpoints for the CoreNGN Code Graph."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, NoReturn, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from .service import CodeGraphService, GraphValidationError

logger = logging.getLogger(__name__)


class GraphIndexRequest(BaseModel):
    """Body for ``POST /graph/index``."""

    repo_path: str = Field(..., min_length=1)
    force: bool = False


class GraphExportHtmlRequest(BaseModel):
    """Optional body for ``POST /graph/export-html``."""

    repo: Optional[str] = None


def _raise_for_graph_error(exc: GraphValidationError) -> NoReturn:
    raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def build_graph_router(graph_service: CodeGraphService) -> APIRouter:
    """Construct the ``/graph/*`` FastAPI router bound to ``graph_service``."""
    router = APIRouter(prefix="/graph", tags=["code-graph"])

    @router.post("/index", status_code=202)
    async def graph_index(request: GraphIndexRequest) -> dict[str, Any]:
        try:
            return await graph_service.enqueue_index(request.repo_path, force=request.force)
        except GraphValidationError as exc:
            _raise_for_graph_error(exc)
        except Exception as exc:
            logger.exception("Unexpected error queueing /graph/index")
            raise HTTPException(status_code=500, detail="Failed to schedule code graph index.") from exc

    @router.get("/status")
    async def graph_status() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(graph_service.get_status)
        except Exception as exc:
            logger.exception("Unexpected error in /graph/status")
            raise HTTPException(status_code=500, detail="Failed to read code graph status.") from exc

    @router.get("/search")
    async def graph_search(
        repo: Optional[str] = None,
        q: str = "",
        limit: int = 20,
        kind: Optional[str] = None,
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                graph_service.search_nodes, repo, q, limit=limit, kind=kind
            )
        except GraphValidationError as exc:
            _raise_for_graph_error(exc)
        except Exception as exc:
            logger.exception("Unexpected error in /graph/search")
            raise HTTPException(status_code=500, detail="Code graph search failed.") from exc

    @router.get("/neighbors")
    async def graph_neighbors(
        repo: Optional[str] = None,
        node: str = "",
        depth: int = 1,
        direction: str = "both",
        relations: Optional[str] = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        rel_list = [r.strip() for r in relations.split(",") if r.strip()] if relations else None
        try:
            return await asyncio.to_thread(
                graph_service.get_neighbors,
                repo,
                node,
                depth=depth,
                direction=direction,
                relations=rel_list,
                limit=limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except GraphValidationError as exc:
            _raise_for_graph_error(exc)
        except Exception as exc:
            logger.exception("Unexpected error in /graph/neighbors")
            raise HTTPException(status_code=500, detail="Code graph neighbor traversal failed.") from exc

    @router.get("/path")
    async def graph_path(
        repo: Optional[str] = None,
        from_node: str = Query("", alias="from"),
        to_node: str = Query("", alias="to"),
        max_depth: int = 6,
        directed: bool = False,
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                graph_service.find_path,
                repo,
                from_node,
                to_node,
                max_depth=max_depth,
                directed=directed,
            )
        except GraphValidationError as exc:
            _raise_for_graph_error(exc)
        except Exception as exc:
            logger.exception("Unexpected error in /graph/path")
            raise HTTPException(status_code=500, detail="Code graph path search failed.") from exc

    @router.get("/impact")
    async def graph_impact(
        repo: Optional[str] = None,
        node: str = "",
        depth: int = 4,
        limit: int = 200,
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                graph_service.get_impact,
                repo,
                node,
                depth=depth,
                limit=limit,
            )
        except GraphValidationError as exc:
            _raise_for_graph_error(exc)
        except Exception as exc:
            logger.exception("Unexpected error in /graph/impact")
            raise HTTPException(status_code=500, detail="Code graph impact analysis failed.") from exc

    @router.get("/context")
    async def graph_context(
        repo: Optional[str] = None,
        q: str = "",
        budget: int = 6000,
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(graph_service.get_context, repo, q, budget=budget)
        except GraphValidationError as exc:
            _raise_for_graph_error(exc)
        except Exception as exc:
            logger.exception("Unexpected error in /graph/context")
            raise HTTPException(status_code=500, detail="Code graph context assembly failed.") from exc

    @router.post("/export-html")
    @router.get("/export-html")
    async def graph_export_html(
        repo: Optional[str] = None,
        body: Optional[GraphExportHtmlRequest] = None,
    ) -> dict[str, Any]:
        target_repo = (body.repo if body and body.repo else repo)
        try:
            return await asyncio.to_thread(graph_service.export_html, target_repo)
        except GraphValidationError as exc:
            _raise_for_graph_error(exc)
        except Exception as exc:
            logger.exception("Unexpected error in /graph/export-html")
            raise HTTPException(status_code=500, detail="Code graph HTML export failed.") from exc

    @router.delete("/repo")
    async def graph_delete_repo(repo: str) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(graph_service.delete_repo, repo)
        except GraphValidationError as exc:
            _raise_for_graph_error(exc)
        except Exception as exc:
            logger.exception("Unexpected error in DELETE /graph/repo")
            raise HTTPException(status_code=500, detail="Failed to delete repository graph.") from exc

    @router.post("/purge")
    async def graph_purge_all() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(graph_service.purge_all)
        except Exception as exc:
            logger.exception("Unexpected error in POST /graph/purge")
            raise HTTPException(status_code=500, detail="Failed to purge code graphs.") from exc

    return router
