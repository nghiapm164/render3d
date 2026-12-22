"""Các lỗi của Render3D, kèm thông điệp tiếng Việt và gợi ý khắc phục."""

from __future__ import annotations


class Render3DError(Exception):
    """Lỗi có thông điệp thân thiện cho người dùng."""

    def __init__(self, message: str, hint: str = "", detail: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.detail = detail

    def user_text(self) -> str:
        text = self.message
        if self.hint:
            text += f"\nGợi ý: {self.hint}"
        return text

    def __str__(self) -> str:
        return self.user_text()


class CancelledError(Render3DError):
    def __init__(self, message: str = "Đã dừng theo yêu cầu.") -> None:
        super().__init__(message)


class ToolsMissingError(Render3DError):
    pass


LAUNCH_FAILED = -9999  # runner trả về khi không khởi động được tiến trình (thiếu file, bị chặn…)


class ToolFailedError(Render3DError):
    def __init__(self, tool: str, exit_code: int, log_tail: str, hint: str = "") -> None:
        if exit_code == LAUNCH_FAILED:
            message = f"Không khởi động được công cụ {tool}."
            hint = hint or ("Công cụ bị thiếu hoặc bị phần mềm diệt virus chặn — mở Công cụ → "
                            "Tải bản khuyến nghị để cài lại.")
        else:
            code = exit_code & 0xFFFFFFFF  # NTSTATUS (≥ 0xC0000000) hiện dạng hex cho dễ tra
            shown = f"0x{code:08X}" if code >= 0xC0000000 else str(exit_code)
            message = f"Công cụ {tool} kết thúc với lỗi (mã {shown})."
        super().__init__(
            message,
            hint=hint or "Xem nhật ký chi tiết trong thẻ Xử lý hoặc thư mục logs của dự án.",
            detail=log_tail,
        )
        self.tool = tool
        self.exit_code = exit_code


class ReconstructionError(Render3DError):
    """Dữ liệu không đủ để dựng (ví dụ quá ít ảnh định vị được)."""
