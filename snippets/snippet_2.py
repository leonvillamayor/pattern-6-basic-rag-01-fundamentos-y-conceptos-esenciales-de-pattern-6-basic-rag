"""
Pattern 6: Basic RAG — Episodio 1
Chunking: el arte de cortar documentos sin perder el sentido.

Ejecutar:  pip install langchain-text-splitters
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    SentenceTransformersTokenTextSplitter,
)


# Documento de ejemplo: un párrafo largo que simula un artículo técnico.
DOCUMENTO_EJEMPLO: str = """
Retrieval-Augmented Generation (RAG) es un patrón que combina un recuperador
de información con un modelo generativo. El recuperador busca fragmentos
relevantes en una base de conocimiento y el generador los usa como contexto
para producir respuestas más precisas y fundamentadas.

Uno de los pilares del RAG es la calidad del chunking. Si los trozos son
demasiado grandes, el modelo pierde foco; si son demasiado pequeños, se
rompe el contexto semántico. El chunking determinará qué tan bien el
recuperador encuentra la información correcta.

Existen tres familias principales de estrategias de chunking:
(1) por tamaño fijo (fixed-size), donde se corta cada N caracteres con un
solapamiento opcional;
(2) por estructura semántica, donde se respeta la jerarquía del documento
(encabezados, secciones, párrafos);
(3) por tokens, alineando los trozos con el límite real del modelo de
embeddings que vayas a usar.

La elección no es trivial: cambiar la estrategia puede mover el recall de
tu recuperador varios puntos porcentuales, lo que se traduce directamente en
la calidad final de las respuestas del LLM.
""".strip()


@dataclass(frozen=True, slots=True)
class Fragmento:
    """Pieza de texto chunked con metadatos mínimos para inspección."""

    indice: int
    texto: str
    caracteres: int


def _mostrar(nombre: str, fragmentos: list[Fragmento]) -> None:
    print(f"\n=== {nombre} ({len(fragmentos)} trozos) ===")
    for f in fragmentos[:4]:  # mostramos los 4 primeros para no saturar
        preview = f.texto.replace("\n", " ")[:80]
        print(f"  [{f.indice:02d}] {f.caracteres:>4} chars | {preview}…")


def chunking_por_caracteres(texto: str, tamano: int = 200, solapamiento: int = 30) -> list[Fragmento]:
    """Estrategia (1): Fixed-size. Simple, predecible, pero ignora la estructura."""
    splitter = CharacterTextSplitter(
        chunk_size=tamano,
        chunk_overlap=solapamiento,
        separator="",  # corta por carácter puro
        strip_whitespace=True,
    )
    return [Fragmento(i, c, len(c)) for i, c in enumerate(splitter.split_text(texto))]


def chunking_recursivo(texto: str, tamano: int = 200, solapamiento: int = 30) -> list[Fragmento]:
    """Estrategia (2): Recursive. La opción recomendada por defecto.

    Intenta cortar primero por párrafos, luego por oraciones y, si hace
    falta, por palabras. Así conserva coherencia semántica sin fragmentar
    ideas a la mitad.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=tamano,
        chunk_overlap=solapamiento,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [Fragmento(i, c, len(c)) for i, c in enumerate(splitter.split_text(texto))]


def chunking_por_tokens(texto: str, tokens_por_trozo: int = 50) -> Iterator[Fragmento]:
    """Estrategia (3): Token-based. Alinea los chunks con el tokenizer del embedding model."""
    splitter = SentenceTransformersTokenTextSplitter(
        tokens_per_chunk=tokens_por_trozo,
        chunk_overlap=10,
    )
    for i, c in enumerate(splitter.split_text(texto)):
        yield Fragmento(i, c, len(c))


def main() -> None:
    fijo = chunking_por_caracteres(DOCUMENTO_EJEMPLO)
    _mostrar("Fixed-size", fijo)

    recursivo = chunking_recursivo(DOCUMENTO_EJEMPLO)
    _mostrar("Recursive (recomendado)", recursivo)

    por_tokens = list(chunking_por_tokens(DOCUMENTO_EJEMPLO))
    _mostrar("Token-based", por_tokens)

    print(
        "\nObserva cómo el recursivo respeta mejor los límites de las "
        "oraciones y, aun así, nunca excede el tamaño máximo configurado."
    )


if __name__ == "__main__":
    main()