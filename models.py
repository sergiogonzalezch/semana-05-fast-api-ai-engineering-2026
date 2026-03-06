from pydantic import BaseModel, ConfigDict, Field
from typing import Optional


class User(BaseModel):
    name: str
    age: int
    email: str


class AIConfig(BaseModel):
    model_name: str
    prompt: str
    max_tokens: int = 150
    temperature: float = 0.7
    system_message: Optional[str] = None


class PromptRequest(BaseModel):
    prompt: str = Field(..., min_length=10, max_length=1000)
    max_tokens: int = Field(default=150, ge=10, le=2000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class GenerationResponse(BaseModel):
    prompt: str
    generated_text: str
    tokens_used: int
    model: str


class ModelConfig(BaseModel):
    config_id: str
    model_name: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=150, ge=10, le=2000)

    model_config = ConfigDict(
        json_schema_extra= {
            "examples": [
                {
                    "config_id": "config_001",
                    "model_name": "gpt-4",
                    "temperature": 0.7,
                    "max_tokens": 200,
                }
            ]
        }
    )


class LLMGenerationRequest(BaseModel):
    config_id: str
    prompt: str = Field(..., min_length=10, max_length=1000)


class ModelSettings(BaseModel):
    max_tokens: int = 150
    temperature: float = 0.7


class CompleteRequest(BaseModel):
    prompt: str
    settings: ModelSettings
    user_id: str


class Document(BaseModel):
    title: str
    content: str = Field(..., min_length=50)
    tags: Optional[list[str]] = None


class ErrorResponse(BaseModel):
    """Respuesta de error estandarizada."""

    error: str
    message: str
    code: int


class Summarize(BaseModel):
    text: str = Field(..., min_length=100)
    max_summary_length: int = 50


class ChatRequest(BaseModel):
    """Request para un chatbot conversacional."""

    message: str = Field(
        ..., min_length=1, max_length=500, description="Mensaje del usuario"
    )
    conversation_id: str = Field(..., description="ID único de la conversación")
    temperature: float = Field(
        default=0.7, ge=0.0, le=2.0, description="Temperatura del modelo"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "message": "¿Qué es machine learning?",
                "conversation_id": "conv_12345",
                "temperature": 0.7,
            }
        }
    )
