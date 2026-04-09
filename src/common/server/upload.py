"""
文件/图片上传端点 — 支持多模态输入的服务端文件处理。

功能:
  - 图片上传 (multipart form-data)
  - 自动预处理 (压缩/格式转换)
  - 临时文件管理 (自动清理)
  - 文件大小与类型验证
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# 上传限制
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10MB — 单文件最大
MAX_UPLOADS_PER_REQUEST = 5  # 每次请求最多文件数
ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
    "image/heic",
    "image/heif",
}
UPLOAD_DIR_NAME = "uploads"


def _get_upload_dir() -> Path:
    """获取上传文件临时目录。"""
    from src import get_project_root

    upload_dir = get_project_root() / "data" / UPLOAD_DIR_NAME
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


class UploadManager:
    """上传文件管理器。

    负责文件存储、元数据追踪、过期清理。
    上传的文件存储在 data/uploads/ 下, 24 小时后自动清理。
    """

    # 文件保留时长 (秒)
    FILE_TTL = 24 * 3600  # 24 小时

    def __init__(self) -> None:
        self._upload_dir = _get_upload_dir()
        self._metadata: Dict[str, Dict[str, Any]] = {}

    def save_image(
        self,
        content: bytes,
        filename: str,
        content_type: str,
    ) -> Dict[str, Any]:
        """保存上传的图片, 返回元数据。

        Args:
            content: 文件字节内容
            filename: 原始文件名
            content_type: MIME 类型

        Returns:
            {"upload_id": str, "filename": str, "size": int,
             "content_type": str, "base64": str, "path": str}

        Raises:
            ValueError: 文件类型不允许或超过大小限制
        """
        # 验证类型
        if content_type not in ALLOWED_IMAGE_TYPES:
            raise ValueError(
                f"不支持的图片类型: {content_type}, "
                f"允许: {', '.join(sorted(ALLOWED_IMAGE_TYPES))}"
            )

        # 验证大小
        if len(content) > MAX_UPLOAD_SIZE:
            raise ValueError(
                f"文件过大: {len(content)} bytes, "
                f"最大: {MAX_UPLOAD_SIZE // (1024*1024)}MB"
            )

        # 预处理图片
        from src.infrastructure.llm.multimodal import preprocess_image

        base64_data, final_type = preprocess_image(content, content_type)

        # 生成唯一 ID 和文件名
        upload_id = uuid.uuid4().hex[:12]
        ext = _type_to_ext(final_type)
        safe_name = f"{upload_id}{ext}"
        save_path = self._upload_dir / safe_name
        save_path.write_bytes(content)

        meta = {
            "upload_id": upload_id,
            "filename": filename,
            "size": len(content),
            "content_type": final_type,
            "base64": base64_data,
            "path": str(save_path),
            "created_at": time.time(),
        }
        self._metadata[upload_id] = meta
        logger.info("图片已保存: %s (%d bytes) → %s", filename, len(content), safe_name)
        return meta

    def get(self, upload_id: str) -> Optional[Dict[str, Any]]:
        """获取上传文件的元数据。"""
        return self._metadata.get(upload_id)

    def list_uploads(self) -> List[Dict[str, Any]]:
        """列出所有有效的上传。"""
        self._cleanup_expired()
        return [
            {k: v for k, v in m.items() if k != "base64"}
            for m in self._metadata.values()
        ]

    def delete(self, upload_id: str) -> bool:
        """删除上传文件。"""
        meta = self._metadata.pop(upload_id, None)
        if meta:
            try:
                Path(meta["path"]).unlink(missing_ok=True)
            except Exception:
                pass
            return True
        return False

    def _cleanup_expired(self) -> None:
        """清理过期的上传文件。"""
        now = time.time()
        expired = [
            uid
            for uid, m in self._metadata.items()
            if now - m["created_at"] > self.FILE_TTL
        ]
        for uid in expired:
            self.delete(uid)
        if expired:
            logger.info("已清理 %d 个过期上传文件", len(expired))


def _type_to_ext(content_type: str) -> str:
    """MIME 类型转文件扩展名。"""
    mapping = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/gif": ".gif",
        "image/webp": ".webp",
    }
    return mapping.get(content_type, ".jpg")


# ─── 全局单例 ────────────────────────────────────────────────────

_upload_manager: Optional[UploadManager] = None


def get_upload_manager() -> UploadManager:
    """获取全局 UploadManager 单例。"""
    global _upload_manager
    if _upload_manager is None:
        _upload_manager = UploadManager()
    return _upload_manager
