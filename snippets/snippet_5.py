from llama_index.multi_modal_llms.openai import OpenAIMultiModal

mm_llm = OpenAIMultiModal(model="gpt-4o", max_new_tokens=300)

response = mm_llm.complete(
    prompt="Describe esta imagen de un motor industrial "
           "en detalle, incluyendo texto o etiquetas legibles.",
    image=["./motor_diagram.png"],
)
text_chunk = response.text