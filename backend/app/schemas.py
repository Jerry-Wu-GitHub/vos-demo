"""Shared Pydantic schemas for REST responses."""
from typing import Any, Generic, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class BaseSchema(BaseModel):
    """Base schema that converts snake_case fields to lower camel case JSON."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        extra="forbid",
    )


class ErrorResponse(BaseSchema):
    """Unified error response payload."""

    code: str = Field(
        description="业务错误码，语义化字符串，如 UNAUTHORIZED",
    )
    message: str = Field(
        description="人类可读的错误提示文案",
    )
    details: Optional[dict[str, Any]] = Field(
        description="附加详情，存放扩展上下文",
        default=None,
    )
    request_id: Optional[str] = Field(
        description="请求追踪ID",
        default=None,
    )


Data = TypeVar("Data")


class ApiResponse(BaseSchema, Generic[Data]):
    """Unified response envelope for business data."""

    data: Optional[Data] = Field(
        description="业务数据",
        default=None,
    )
    meta: Optional[dict[str, Any]] = Field(
        description="元数据",
        default=None,
    )


class ModelStatusSchema(BaseSchema):
    """Runtime status of a single loaded model."""

    loaded: bool = Field(description="模型是否已加载")
    kind: str = Field(description="模型类别，如 sam2、sam3_video 或 sam3_image")
    pinned: int = Field(description="当前固定引用计数")
    idle_seconds: float = Field(description="距离上次使用的空闲秒数")


class HealthDataSchema(BaseSchema):
    """Health check business data."""

    status: str = Field(description="服务健康状态")
    idle_timeout_seconds: int = Field(description="模型空闲释放时长（秒）")
    models: dict[str, ModelStatusSchema] = Field(description="当前已加载模型状态")


class OptionItemSchema(BaseSchema):
    """A selectable model or optimization scheme option."""

    value: str = Field(description="选项值")
    label: str = Field(description="展示文案")


class OptionsDataSchema(BaseSchema):
    """Selectable base models and optimization schemes."""

    base_models: list[OptionItemSchema] = Field(description="可用基模列表")
    schemes: list[OptionItemSchema] = Field(description="可用优化方案列表")


class MessageDataSchema(BaseSchema):
    """Simple informational message data."""

    message: str = Field(description="提示信息")
