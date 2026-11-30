"""Read a user-selected Wuuud v1 incremental JSON export, never the client database."""
from __future__ import annotations

import hashlib
import json
import ntpath
import re
import stat
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from .chat_limits import MAX_MESSAGE_CHARS
from .chats import Attachment, ChatMessage, OFFLINE_MAX_BYTES, OFFLINE_MAX_MESSAGES, digest, normalize_time
from .config import SUPPORTED_EXTENSIONS
from .wechat_files import EXPORT_VERIFY_LIMIT, file_digest
from .weflow import SyncCancelled, WeFlowError
from .weflow_protocol import MessageContentError, decode_forward_record

MARKER = ".wechat-chat-export.json"
KIND = "wuuud_export"
MANIFEST_LIMIT = 32 * 1024 ** 2


def checked_export_path(path: Path) -> None:
    if not path.is_absolute() or str(path).startswith(("//", "\\\\")):
        raise WeFlowError("请选择本地导出目录", code="file_path_invalid")
    try:
        for entry in (*reversed(path.parents), path):
            info = entry.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise WeFlowError("导出路径包含链接或联接点，未读取", code="file_path_invalid")
    except OSError:
        raise WeFlowError("导出目录或文件不存在或不可读取", code="file_missing") from None


def relative_file(root, value, prefix=None):
    if not isinstance(value, str) or not value or len(value) > 2048 or "\\" in value:
        raise ValueError("清单中的相对路径无效")
    parts = value.split("/")
    if (prefix and parts[0] != prefix or any(p in {"", ".", ".."} or ":" in p or ntpath.isreserved(p) for p in parts)):
        raise ValueError("清单中的路径不在允许的导出范围内")
    path = root.joinpath(*parts)
    checked_export_path(path)
    return path


def _read_json(path, limit, expected=None):
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"导出 JSON 不存在或超过 {limit // 1024 ** 2} MiB，请在导出工具中缩小范围")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("导出 JSON 超限")
    sha = hashlib.sha256(raw).hexdigest()
    if expected is not None and (expected.get("sha256") != sha or expected.get("size") != len(raw)):
        raise ValueError("消息文件与导出清单不一致，请等导出完成后重试")
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("导出 JSON 损坏或不是 UTF-8") from None
    if not isinstance(data, dict):
        raise ValueError("导出 JSON 结构无效")
    return data, sha


def open_export(selected):
    root = Path(selected).absolute()
    checked_export_path(root)
    if not root.is_dir() or root.parent == root:
        raise ValueError("请选择 Wuuud 的 JSON 增量目录，不支持账号归档、ZIP 或磁盘根目录")
    if not (root / MARKER).is_file():
        children = []
        for sub in root.iterdir():
            try:
                checked_export_path(sub)
            except WeFlowError:
                continue
            if sub.is_dir() and (sub / MARKER).is_file():
                children.append(sub)
                if len(children) > 1:
                    break
        if len(children) != 1:
            raise ValueError("请选择一个含 .wechat-chat-export.json 的 Wuuud 增量目录（文件格式选 JSON）")
        root = children[0]
    meta, _ = _read_json(relative_file(root, MARKER), MANIFEST_LIMIT)
    config = meta.get("config")
    if (meta.get("artifactType") != "wechat-chat-incremental-folder" or meta.get("schemaVersion") != 1
            or not isinstance(config, dict) or config.get("format") != "json"):
        raise ValueError("仅支持 Wuuud 第 1 版 JSON 增量目录，请重新选择导出格式")
    if config.get("privacyMode") is not False:
        raise ValueError("匿名导出不能稳定识别会话，请选择未匿名的本地导出")
    if (not isinstance(meta.get("account"), str) or not _identifier(meta["account"]) or not isinstance(meta.get("files"), dict)
            or not isinstance(meta.get("conversations"), dict) or not meta["conversations"]):
        raise ValueError("导出清单缺少账号、会话或文件表")
    return root, meta


def _identifier(value):
    if type(value) not in (str, int):
        return ""
    text = str(value).strip()
    return text if 0 < len(text) <= 512 and not re.search(r"[\x00-\x1f\ud800-\udfff]", text) else ""


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def _md5(value):
    value = _text(value).lower()
    return value if re.fullmatch(r"[a-f0-9]{32}", value) else ""


@dataclass
class Conversation:
    username: str
    name: str
    checksum: str
    messages: list[ChatMessage] = field(default_factory=list)
    media_issues: Counter = field(default_factory=Counter)
    partial_forwards: int = 0
    invalid_messages: int = 0


class WuuudReader:
    def __init__(self, selected, *, cancel=lambda: False):
        self.root, self.meta = open_export(selected)
        self.account = self.meta["account"]
        self.account_key = digest(self.account)
        self.cancel = cancel
        self.verified = {}
        # An upstream key reused for a different conversation must require a new selection.
        self.entries = {self._scope_key(key, desc): desc for key, desc in self.meta["conversations"].items()}

    @staticmethod
    def _scope_key(key, desc):
        meta = desc.get("meta") if isinstance(desc, dict) else None
        username = _identifier(meta.get("username")) if isinstance(meta, dict) else ""
        identity = username or (desc.get("directory") if isinstance(desc, dict) else None)
        return digest(json.dumps([key, identity], ensure_ascii=True))

    def check(self):
        if self.cancel():
            raise SyncCancelled("离线导入已暂停")

    def catalog(self):
        """Only manifest metadata. The picker never opens a conversation or attachment."""
        rows = []
        for i, (key, desc) in enumerate(self.entries.items(), 1):
            desc = desc if isinstance(desc, dict) else {}
            count = desc.get("messageCount")
            rows.append((key, _identifier(desc.get("displayName")) or f"会话 {i}",
                         count if type(count) is int and count >= 0 else None, desc.get("isGroup")))
        return rows

    def selected(self, scope):
        entries = self.entries
        if scope is None:
            return entries.items()
        if scope["account"] != self.account_key:
            raise ValueError("导出账号已改变，请重新选择会话")
        keys = set(scope["keys"])
        if not keys or not keys.issubset(entries):
            raise ValueError("导出会话已改变，请重新选择范围")
        return [(key, desc) for key, desc in entries.items() if key in keys]

    def _verified_copy(self, rel, expected):
        if rel not in self.verified:
            path = relative_file(self.root, rel, "media")
            sha, md5, size = file_digest(path, self.cancel, limit=EXPORT_VERIFY_LIMIT)
            if sha != expected["sha256"] or size != expected.get("size"):
                raise WeFlowError("副本与导出清单不一致", code="file_mismatch")
            self.verified[rel] = str(path), md5, size
        return self.verified[rel]

    def _attachment(self, info, media, kind, row):
        rel = _text(media.get("path"))
        title = _text(row.get("title") or media.get("title")) if kind == "file" else ""
        name = PureWindowsPath(title or rel).name[:240] or ("图片" if kind == "image" else "文件")
        md5 = _md5(row.get("fileMd5") or media.get("md5")) if kind == "file" else ""
        size_str = str(row.get("fileSize") or "") if kind == "file" else ""
        size = int(size_str) if re.fullmatch(r"[0-9]{1,18}", size_str) else None
        att = Attachment(name, size=size, md5=md5)
        expected = self.meta["files"].get(rel)
        if not isinstance(expected, dict) or not re.fullmatch("[a-f0-9]{64}", str(expected.get("sha256", ""))):
            info.media_issues["not_exported"] += 1
            return att
        att.sha256 = expected["sha256"]
        try:
            path, actual_md5, actual_size = self._verified_copy(rel, expected)
            if size is not None and size != actual_size or md5 and md5 != actual_md5:
                raise WeFlowError("附件与副本不一致", code="file_mismatch")
            suffix, advertised = Path(path).suffix, Path(name).suffix
            if title and advertised.casefold() != suffix.casefold():
                # Wuuud file cards may carry a display title rather than a filename.
                if not advertised and suffix.lower() in SUPPORTED_EXTENSIONS and md5 and size == actual_size:
                    att.name = name + suffix
                else:
                    raise WeFlowError("附件类型与副本不一致", code="file_mismatch")
            att.path, att.size = path, actual_size
        except SyncCancelled:
            raise
        except WeFlowError as exc:
            info.media_issues[exc.code] += 1
        except (ValueError, OSError):
            info.media_issues["unreadable"] += 1
        return att

    def read(self, desc):
        self.check()
        if not isinstance(desc, dict) or not isinstance(desc.get("directory"), str):
            raise ValueError("会话清单缺少目录")
        rel = desc["directory"] + "/messages.json"
        expected = self.meta["files"].get(rel)
        if not isinstance(expected, dict):
            raise ValueError("消息文件未列入清单")
        data, sha = _read_json(relative_file(self.root, rel, "conversations"), OFFLINE_MAX_BYTES, expected)
        conv, rows = data.get("conversation"), data.get("messages")
        if (data.get("schemaVersion") != 1 or data.get("account") != self.account or not isinstance(conv, dict)
                or not _identifier(conv.get("username")) or not isinstance(rows, list)):
            raise ValueError("消息文件缺少会话身份，或与当前导出账号不一致")
        if len(rows) > OFFLINE_MAX_MESSAGES:
            raise ValueError("单个离线会话超过 10 万条，请缩小导出范围")
        username = _identifier(conv["username"])
        meta = desc.get("meta")
        if isinstance(meta, dict) and meta.get("username") and meta["username"] != username:
            raise ValueError("消息文件不属于所选会话")
        info = Conversation(username, _identifier(conv.get("displayName")) or username, sha)
        ids = set()
        for row in rows:
            self.check()
            try:
                msg = self._message(info, row)
                msg.validate()
            except (TypeError, ValueError):
                info.invalid_messages += 1
                continue
            if msg.external_id in ids:
                raise ValueError("会话出现重复消息标识，未覆盖已有索引")
            ids.add(msg.external_id)
            info.messages.append(msg)
        return info

    def _message(self, info, row):
        if not isinstance(row, dict) or row.get("conversationUsername", info.username) != info.username:
            raise ValueError("消息会话不符")
        external = _identifier(row.get("serverIdStr")) or _identifier(row.get("serverId"))
        if not external or external == "0":
            local = _identifier(row.get("id")) or _identifier(row.get("localId"))
            if not local:
                raise ValueError("消息没有稳定标识")
            external = "local:" + local
        kind = _text(row.get("renderType"))
        body = _text(row.get("content")) or _text(row.get("title")) or "[非文本消息]"
        preview = body
        is_forward = kind.lower() == "chathistory"
        attachments, items = [], ()
        if is_forward:
            try:
                body, attachments, partial, items = decode_forward_record(_text(row.get("recordItem")))
                info.partial_forwards += int(partial)
            except MessageContentError:
                info.partial_forwards += 1
                body = "[合并转发 · 子项未解析]\n" + preview
        if kind in {"image", "file"}:
            refs = row.get("offlineMedia") or []
            if not isinstance(refs, list) or len(refs) > 12:
                raise ValueError("附件条目结构无效")
            refs = [r for r in refs if isinstance(r, dict) and r.get("kind") == kind]
            attachments = [self._attachment(info, r, kind, row) for r in refs or [{}]]
        quote = _text(row.get("quoteContent")) or _text(row.get("quoteTitle"))
        quote_sender = _identifier(row.get("quoteUsername"))
        reply = _identifier(row.get("quoteServerId"))
        if quote:
            text = f"\n引用快照（不是附件正文） {quote_sender}: {quote[:240]}"
            if len(body) + len(text) <= MAX_MESSAGE_CHARS:
                body += text
        direction = row.get("isSent")
        return ChatMessage(external, body, _identifier(row.get("senderDisplayName")) or _identifier(row.get("senderUsername")),
                           normalize_time(row.get("createTime")), attachments, reply if reply and reply != "0" else None,
                           is_forward, _identifier(row.get("senderUsername")), bool(direction) if direction in (True, False) else None,
                           kind, preview if preview != body else None, quote, quote_sender, items)

    def key(self, username):
        return "wuuud:" + digest(json.dumps([self.account, username], ensure_ascii=True))
