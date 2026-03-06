import random
import time
from fastapi import FastAPI, HTTPException, Request
from typing import Optional
from models import (
    AIConfig,
    PromptRequest,
    GenerationResponse,
    User,
    ModelConfig,
    LLMGenerationRequest,
    Document,
    Summarize,
    ChatRequest,
    ErrorResponse,
)
from fastapi.responses import JSONResponse


app = FastAPI(
    title="AI Assistant API",
    description="""
    ## API de Asistente de AI 🚀
    
    Esta API permite interactuar con modelos de lenguaje para:
    
    * **Generar texto** a partir de prompts
    * **Chatear** de forma conversacional
    * **Validar y configurar** modelos de AI
    
    Construida con FastAPI y Pydantic para máxima velocidad y validación.
    """,
    version="1.0.0",
    contact={
        "name": "Tu Nombre",
        "email": "tunombre@example.com",
    },
    license_info={
        "name": "MIT",
    },
)

configurations = {}
SUPPORTED_MODELS = ["gpt-4", "gpt-3.5-turbo", "claude-3"]
request_count = {"count": 0, "reset_time": time.time() + 60}


@app.get("/")
async def root():
    return {"message": "AI Service is running"}


@app.get("/health", tags=["Health"], include_in_schema=False)
async def health_check():
    return {"status": "healthy", "service": "AI Service", "version": "1.0.0"}


@app.get("/hello/{name}", tags=["General"])
async def greet_user(name: str):
    return {"message": f"Hello, {name}! Welcome to the AI Service."}


@app.get("/square/{number}", tags=["General"])
async def calculate_square(number: float):
    return {"number": number, "square": number**2}


@app.get("/greet", tags=["General"])
async def greet_with_options(name: str = "Usuario", formal: bool = False):
    """
    Saluda a un usuario por su nombre.
    Este endpoint recibe un nombre como parámetro de ruta
    y devuelve un mensaje de bienvenida personalizado.
    """

    if formal:
        return {"message": f"Good day, {name}. It is a pleasure to meet you."}
    else:
        return {"message": f"Hey {name}! Nice to see you!"}


@app.get("/multiply/{a}/{b}", tags=["General"])
async def multiply(a: int, b: int):
    return {"a": a, "b": b, "product": a * b}


@app.get("/title", tags=["General"])
async def title(topic: str, style: str = "formal"):
    if style == "casual":
        title = f"Todo sobre {topic} - ¡Aprende ya!"
    else:
        title = f"Introduccion formal a {topic}"
    return {"title": title, "topic": topic, "style": style}


@app.post("/users", tags=["Users"])
async def create_user(user: User):
    """Crea un usuario nuevo."""
    return {"message": f"Usuario {user.name} creado exitosamente", "user": user}


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Captura cualquier excepción no manejada y devuelve una respuesta genérica.
    """
    return JSONResponse(
        status_code=500,
        content={
            "error": "INTERNAL_ERROR",
            "message": "Ocurrió un error inesperado. Por favor contacta al equipo de soporte.",
            "path": str(request.url),
        },
    )


@app.post("/ai/configure", tags=["AI"])
async def configure_ai(config: AIConfig):
    response = {
        "status": "configured",
        "model": config.model_name,
        "prompt_length": len(config.prompt),
        "settings": {
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
        },
    }
    if config.system_message:
        response["system_message"] = config.system_message
    return response


@app.post("/ai/validate-model", tags=["AI"])
async def validate_model_config(config: AIConfig):
    if config.model_name not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Modelo '{config.model_name}' no soportado. Usa uno de: {SUPPORTED_MODELS}",
        )

    return {
        "status": "valid",
        "model": config.model_name,
        "message": "Configuración válida",
    }


@app.get("/model/{model_name}", tags=["AI"])
async def config_model(
    model_name: str = "gpt-4", temperature: float = 0.7, max_tokens: int = 150
):
    return {
        "model": model_name,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "status": "configured",
    }


@app.get("/prompt/{task}", tags=["Prompts"])
async def generate_prompt(
    task: str, context: Optional[str] = None, max_tokens: int = 100
):
    prompt = f"Tarea: {task}"
    if context:
        prompt += f"\nContexto: {context}"

    return {"prompt": prompt, "max_tokens": max_tokens, "task": task}


@app.post("/ai/generate", tags=["AI"])
async def generate_text(request: PromptRequest):
    """
    Genera texto usando un modelo de lenguaje.

    **Parámetros:**
    - `prompt`: Texto de entrada para el modelo (10-1000 caracteres)
    - `max_tokens`: Máximo de tokens a generar (10-2000)
    - `temperature`: Controla la creatividad del modelo (0.0-2.0)

    **Ejemplo de uso:**
    ```json
    {
      "prompt": "Explica qué es FastAPI",
      "max_tokens": 200,
      "temperature": 0.7
    }
    ```
    """
    generated_text = f"[Respuesta generada para: {request.prompt[:30]}...]"
    return {
        "prompt": request.prompt,
        "generated_text": generated_text,
        "config": {
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        },
    }


@app.post("/ai/generate-structured", response_model=GenerationResponse, tags=["AI"])
async def generate_structured(request: PromptRequest):
    return GenerationResponse(
        prompt=request.prompt,
        generated_text=f"Respuesta para: {request.prompt[:30]}...",
        tokens_used=len(request.prompt) // 4,
        model="gpt-4",
    )


@app.post("/ai/generate-safe", tags=["AI"])
async def generate_with_safety(request: PromptRequest):
    if request.temperature > 1.5 and request.max_tokens > 500:
        raise HTTPException(
            status_code=400,
            detail="Por seguridad, no puedes usar temperature > 1.5 con max_tokens > 500.",
        )

    if len(request.prompt) < 20 and request.max_tokens > 1000:
        raise HTTPException(
            status_code=400,
            detail="Prompt muy corto para generar tantos tokens. Proporciona más contexto.",
        )

    generated = f"Texto generado para: {request.prompt[:30]}..."
    # return {"prompt": request.prompt, "generated": generated}
    return {
        "prompt": request.prompt,
        "generated_text": generated,
        "config": {
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        },
    }


@app.post("/ai/generate-external", tags=["AI"])
async def generate_with_external(request: PromptRequest):
    try:
        if random.choice([True, False]):
            raise Exception("API del LLM temporalmente no disponible")

        generated = f"Respuesta generada para: {request.prompt[:30]}..."
        return {"status": "success", "generated": generated}
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"No se pudo generar texto: {str(e)}. Intenta nuevamente.",
        )


@app.post("/ai/generate-with-custom-error", tags=["AI"])
async def generate_with_custom_error(request: PromptRequest):
    if len(request.prompt) < 15:
        error_response = ErrorResponse(
            error="PROMPT_TOO_SHORT",
            message="El prompt debe tener al menos 15 caracteres para generar contenido de calidad.",
            code=400,
        )
        raise HTTPException(status_code=400, detail=error_response.dict())

    return {"status": "success", "generated": "Texto generado..."}


@app.post("/config/create", tags=["Configuration"])
async def create_config(config: ModelConfig):
    if config.model_name not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Modelo '{config.model_name}' no soportado. Usa uno de: {SUPPORTED_MODELS}",
        )

    if config.config_id in configurations:
        raise HTTPException(
            status_code=400, detail=f"Configuración '{config.config_id}' ya existe"
        )

    configurations[config.config_id] = config
    return {
        "message": "Configuración creada exitosamente",
        "config_id": config.config_id,
    }


@app.get("/config/{config_id}", tags=["Configuration"])
async def get_config(config_id: str):
    if config_id not in configurations:
        raise HTTPException(
            status_code=404, detail=f"Configuración '{config_id}' no encontrada"
        )
    return configurations[config_id]


@app.post("/llm/generate", tags=["LLM"])
async def generate_with_llm(request: LLMGenerationRequest):
    if request.config_id not in configurations:
        raise HTTPException(
            status_code=404,
            detail=f"Configuración '{request.config_id}' no encontrada",
        )
    config = configurations[request.config_id]
    tokens_used = len(request.prompt) // 4

    return {
        "prompt": request.prompt,
        "generated_text": f"[SIMULACIÓN] Respuesta generada usando {config.model_name}...",
        "config_used": {
            "model_name": config.model_name,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        },
        "tokens_used": tokens_used,
    }


@app.post("/document", tags=["Documents"])
async def create_document(document: Document):
    return {
        "message": f"Documento '{document.title}' creado exitosamente",
        "content": document.content,
        "tags": document.tags,
    }


@app.post("/summarize", tags=["Documents"])
async def summarize_text(text: Summarize):
    if text.max_summary_length > len(text.text) // 2:
        raise HTTPException(
            status_code=400,
            detail="La longitud máxima del resumen no puede ser mayor a la mitad del texto original.",
        )
    summary = text.text[: text.max_summary_length] + "..."
    return {"original_length": len(text.text), "summary": summary}


@app.post("/ai/secure-generate", tags=["AI"])
async def secure_generate(request: PromptRequest, x_api_key: str = ""):
    if x_api_key != "SECRET_API_KEY":
        raise HTTPException(
            status_code=401, detail="API key inválida. Acceso no autorizado."
        )
    return {"status": "success", "generated": f"Texto generado de forma segura"}


@app.post("/ai/generate-limited", tags=["AI"])
async def generate_with_limit(request: PromptRequest):
    current_time = time.time()

    if current_time > request_count["reset_time"]:
        request_count["count"] = 0
        request_count["reset_time"] = current_time + 60

    if request_count["count"] >= 3:
        raise HTTPException(
            status_code=429,
            detail=f"Límite de solicitudes alcanzado. Intenta despues de {int(request_count['reset_time'] - current_time)} segundos.",
        )

    request_count["count"] += 1
    return {
        "status": "success",
        "generated": "Texto generado",
        "requests_remaining": 3 - request_count["count"],
    }


@app.post("/chat", tags=["AI"])
async def chat_endpoint(request: ChatRequest):
    """
    Procesa un mensaje de chat y devuelve una respuesta.

    Este endpoint simula un chatbot conversacional.
    """
    response_message = f"Respuesta al mensaje: {request.message}"
    return {
        "conversation_id": request.conversation_id,
        "response": response_message,
        "temperature_used": request.temperature,
    }
