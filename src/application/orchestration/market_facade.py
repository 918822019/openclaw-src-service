"""Market 应用编排门面。

Phase 1 目标:
- 在不改变 API 行为的前提下, 将 server 路由对市场能力的直接依赖收敛到门面层。
- 提供统一市场 DTO 的最小能力, 供后续前端/接口迁移使用。
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from src.domain.kernel.extension.models import ExtensionRuntimeState, ExtensionStatus
from src.infrastructure.skills.manifest import (
    ManifestValidationError,
    validate_agent_manifest,
    validate_skill_manifest,
)


class MarketApplicationFacade:
    """统一封装 MCP / Agent 市场相关的应用层调用。"""

    def __init__(
        self,
        mcp_market: Any,
        mcp_manager: Any,
        agent_market: Any,
        skill_registry: Any = None,
        skill_installer: Any = None,
        skill_hub_client: Any = None,
    ) -> None:
        self._mcp_market = mcp_market
        self._mcp_manager = mcp_manager
        self._agent_market = agent_market
        self._skill_registry = skill_registry
        self._skill_installer = skill_installer
        self._skill_hub_client = skill_hub_client

    # --- MCP Market ---
    def list_mcp_marketplace(self) -> List[Dict[str, Any]]:
        return self._mcp_market.get_marketplace()

    def install_mcp_from_market(
        self, name: str, env_overrides: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        return self._mcp_market.install_from_market(name, env_overrides)

    # --- MCP Server 管理 ---
    def list_mcp_servers(self) -> List[Dict[str, Any]]:
        return self._mcp_manager.list_servers()

    def add_mcp_server(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self._mcp_market.add_server(body)

    def update_mcp_server(
        self, name: str, body: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        return self._mcp_market.update_server(name, body)

    def remove_mcp_server(self, name: str) -> bool:
        return self._mcp_market.remove_server(name)

    def start_mcp_server(self, name: str) -> Dict[str, Any]:
        return self._mcp_manager.start_server(name)

    def stop_mcp_server(self, name: str) -> Dict[str, Any]:
        return self._mcp_manager.stop_server(name)

    def restart_mcp_server(self, name: str) -> Dict[str, Any]:
        return self._mcp_manager.restart_server(name)

    def get_mcp_server_tools(self, name: str) -> List[Dict[str, Any]]:
        return self._mcp_manager.get_server_tools(name)

    def get_all_mcp_tools(self) -> List[Dict[str, Any]]:
        return self._mcp_manager.get_all_running_tools()

    # --- Agent Market ---
    def list_agents(self, tag: Optional[str] = None) -> List[Dict[str, Any]]:
        return self._agent_market.list_agents(tag=tag)

    def register_agent(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self._agent_market.register_agent(body)

    def update_agent(self, name: str, body: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return self._agent_market.update_agent(name, body)

    def remove_agent(self, name: str) -> bool:
        return self._agent_market.remove_agent(name)

    def get_agent(self, name: str) -> Optional[Dict[str, Any]]:
        return self._agent_market.get_agent(name)

    def build_agent_task_request(
        self,
        name: str,
        command: str,
        extra_params: Optional[Dict[str, Any]] = None,
        llm_strategy: str = "local_first",
        timeout: int = 120,
    ) -> Dict[str, Any]:
        return self._agent_market.build_task_request(
            name=name,
            command=command,
            extra_params=extra_params,
            llm_strategy=llm_strategy,
            timeout=timeout,
        )

    # --- Skill 生态 ---
    def list_installed_skills(self) -> List[Dict[str, Any]]:
        if not self._skill_registry:
            return []
        return self._skill_registry.list_skills()

    def is_skill_installed(self, name: str) -> bool:
        if not self._skill_registry:
            return False
        return bool(self._skill_registry.is_installed(name))

    def install_skill(
        self,
        skill_data: Dict[str, Any],
        env_overrides: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        if not self._skill_installer:
            raise RuntimeError("skill_installer 未配置")
        return self._skill_installer.install(skill_data, env_overrides)

    def uninstall_skill(self, name: str) -> Dict[str, Any]:
        if not self._skill_installer:
            raise RuntimeError("skill_installer 未配置")
        return self._skill_installer.uninstall(name)

    def update_skill(
        self,
        name: str,
        updates: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not self._skill_registry:
            return None
        return self._skill_registry.update_skill(name, updates)

    def import_github_repo(
        self,
        repo_url: str,
        kind: str = "auto",
        auto_install: bool = True,
    ) -> Dict[str, Any]:
        owner, repo = self._parse_github_repo_url(repo_url)
        source_url = f"https://github.com/{owner}/{repo}"
        normalized_kind = kind.strip().lower() or "auto"
        if normalized_kind not in {"auto", "skill", "agent", "both"}:
            raise ValueError("kind 仅支持 auto/skill/agent/both")

        skill_manifest = self._fetch_repo_manifest(owner, repo, "skill.json")
        agent_manifest = self._fetch_repo_manifest(owner, repo, "agent.json")

        def _prepare_skill(manifest: Dict[str, Any]) -> Dict[str, Any]:
            payload = dict(manifest)
            payload.setdefault("source", "github")
            payload.setdefault("source_url", source_url)
            return validate_skill_manifest(payload)

        def _prepare_agent(manifest: Dict[str, Any]) -> Dict[str, Any]:
            payload = dict(manifest)
            payload.setdefault("source", "github")
            payload.setdefault("source_url", source_url)
            return validate_agent_manifest(payload)

        result: Dict[str, Any] = {
            "repo_url": source_url,
            "kind": normalized_kind,
            "auto_install": auto_install,
            "detected": {
                "skill": bool(skill_manifest),
                "agent": bool(agent_manifest),
            },
        }

        try_import_skill = normalized_kind in {"auto", "skill", "both"}
        try_import_agent = normalized_kind in {"auto", "agent", "both"}

        imported_any = False

        if try_import_skill and skill_manifest is not None:
            skill_payload = _prepare_skill(skill_manifest)
            result["skill_manifest"] = skill_payload
            if auto_install:
                result["skill_install"] = self.install_skill(skill_payload)
            imported_any = True

        if try_import_agent and agent_manifest is not None:
            agent_payload = _prepare_agent(agent_manifest)
            result["agent_manifest"] = agent_payload
            if auto_install:
                result["agent_register"] = self.register_agent(agent_payload)
            imported_any = True

        if normalized_kind == "auto" and not imported_any:
            raise ValueError("仓库未发现可导入的 skill.json 或 agent.json")

        if normalized_kind == "skill" and skill_manifest is None:
            raise ValueError("仓库未找到 skill.json")

        if normalized_kind == "agent" and agent_manifest is None:
            raise ValueError("仓库未找到 agent.json")

        if normalized_kind == "both" and (
            skill_manifest is None or agent_manifest is None
        ):
            raise ValueError("kind=both 要求仓库同时包含 skill.json 与 agent.json")

        return result

    @staticmethod
    def _parse_github_repo_url(repo_url: str) -> tuple[str, str]:
        raw = (repo_url or "").strip()
        pattern = r"^https://github\.com/([^/]+)/([^/#?]+)"
        match = re.match(pattern, raw)
        if not match:
            raise ValueError("repo_url 必须是 https://github.com/<owner>/<repo>")
        owner = match.group(1).strip()
        repo = match.group(2).strip().removesuffix(".git")
        if not owner or not repo:
            raise ValueError("repo_url 缺少 owner 或 repo")
        return owner, repo

    @staticmethod
    def _fetch_repo_manifest(
        owner: str,
        repo: str,
        filename: str,
    ) -> Optional[Dict[str, Any]]:
        branches = ("main", "master")
        for branch in branches:
            url = (
                "https://raw.githubusercontent.com/"
                f"{owner}/{repo}/{branch}/{filename}"
            )
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "OpenClaw-W/1.0"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict):
                    return data
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    continue
                raise ValueError(f"下载 {filename} 失败: HTTP {e.code}") from e
            except (urllib.error.URLError, json.JSONDecodeError) as e:
                raise ValueError(f"读取 {filename} 失败: {e}") from e
            except ManifestValidationError:
                raise
        return None

    @staticmethod
    def _build_runtime_state(installed: bool, enabled: bool) -> Dict[str, Any]:
        state = ExtensionRuntimeState(
            extension_id="",
            status=ExtensionStatus.ENABLED if enabled else ExtensionStatus.INSTALLED,
            enabled=enabled,
            running=False,
            error="",
        )
        payload = asdict(state)
        payload["status"] = state.status.value
        if not installed:
            payload["status"] = ExtensionStatus.INSTALLED.value
            payload["enabled"] = False
        return payload

    # --- 统一 DTO (Phase 1 兼容层) ---
    def list_market_catalog(
        self,
        q: Optional[str] = None,
        extension_type: Optional[str] = None,
        installed: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """返回统一 catalog 结构（Phase4 补齐 extension 语义，保留兼容字段）。"""
        items: List[Dict[str, Any]] = []

        for item in self.list_mcp_marketplace():
            mcp_installed = bool(item.get("installed", False))
            runtime_state = self._build_runtime_state(
                installed=mcp_installed,
                enabled=mcp_installed,
            )
            items.append(
                {
                    "market_type": "mcp",
                    "extension_id": f"mcp.{item.get('name', '')}",
                    "extension_type": "mcp",
                    "name": item.get("name", ""),
                    "display_name": item.get("display_name") or item.get("name", ""),
                    "description": item.get("description", ""),
                    "category": item.get("category", ""),
                    "installed": mcp_installed,
                    "runtime_state": runtime_state,
                    "raw": item,
                }
            )

        for item in self.list_agents():
            runtime_state = self._build_runtime_state(installed=True, enabled=True)
            items.append(
                {
                    "market_type": "agent",
                    "extension_id": f"agent.{item.get('name', '')}",
                    "extension_type": "agent",
                    "name": item.get("name", ""),
                    "display_name": item.get("display_name") or item.get("name", ""),
                    "description": item.get("description", ""),
                    "category": "agent",
                    "installed": True,
                    "runtime_state": runtime_state,
                    "raw": item,
                }
            )

        installed_names: set = set()
        for item in self.list_installed_skills():
            name = item.get("name", "")
            installed_names.add(name)
            enabled = bool(item.get("enabled", True))
            runtime_state = self._build_runtime_state(installed=True, enabled=enabled)
            items.append(
                {
                    "market_type": "skill",
                    "extension_id": f"skill.{name}",
                    "extension_type": "skill",
                    "name": name,
                    "display_name": item.get("display_name") or name,
                    "description": item.get("description", ""),
                    "category": item.get("skill_type", "skill"),
                    "installed": True,
                    "runtime_state": runtime_state,
                    "raw": item,
                }
            )

        # 合并 hub 浏览目录（仅添加未安装条目，避免重复）
        if self._skill_hub_client:
            try:
                hub_skills = self._skill_hub_client.search()
            except Exception:
                hub_skills = []
            for item in hub_skills:
                name = item.get("name", "")
                if name in installed_names:
                    continue
                runtime_state = self._build_runtime_state(
                    installed=False, enabled=False
                )
                items.append(
                    {
                        "market_type": "skill",
                        "extension_id": f"skill.{name}",
                        "extension_type": "skill",
                        "name": name,
                        "display_name": item.get("display_name") or name,
                        "description": item.get("description", ""),
                        "category": item.get("skill_type", "skill"),
                        "installed": False,
                        "runtime_state": runtime_state,
                        "raw": item,
                    }
                )

        normalized_q = (q or "").strip().lower()
        normalized_type = (extension_type or "").strip().lower()

        if normalized_type:
            items = [
                item
                for item in items
                if str(item.get("extension_type", "")).lower() == normalized_type
            ]

        if installed is not None:
            items = [item for item in items if bool(item.get("installed")) is installed]

        if normalized_q:

            def _hit(entry: Dict[str, Any]) -> bool:
                fields = [
                    entry.get("name", ""),
                    entry.get("display_name", ""),
                    entry.get("description", ""),
                    entry.get("category", ""),
                ]
                text = " ".join(str(v) for v in fields).lower()
                return normalized_q in text

            items = [item for item in items if _hit(item)]

        items.sort(
            key=lambda item: (
                0 if bool(item.get("installed")) else 1,
                str(item.get("display_name") or item.get("name") or "").lower(),
            )
        )

        return items
