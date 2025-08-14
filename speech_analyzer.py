import torch
import os
import gradio as gr
from transformers import pipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from ibm_watson_machine_learning.foundation_models.extensions.langchain import WatsonxLLM
from ibm_watson_machine_learning.foundation_models.utils.enums import DecodingMethods
from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams
from ibm_watson_machine_learning.foundation_models import Model

#######------------- LLM-------------####

# IBM Watsonx credentials
my_credentials = {
    "url": "https://us-south.ml.cloud.ibm.com",
    "apikey": "<YOUR_API_KEY>"  # Replace with your actual API key
}

params = {
    GenParams.MAX_NEW_TOKENS: 700,
    GenParams.TEMPERATURE: 0.1,
    GenParams.DECODING_METHOD: DecodingMethods.GREEDY
}

# Initiate LLM instance with LLaMA 3
llm_model = Model(
    model_id='meta-llama/llama-3-2-11b-vision-instruct',
    credentials=my_credentials,
    params=params,
    project_id="skills-network"  # Replace with your Watsonx.ai project ID
)

llm = WatsonxLLM(llm_model)

#######------------- Prompt Template-------------####

temp = """
<s><<SYS>>
List the key points with details from the context: 
[INST] The context : {context} [/INST] 
<</SYS>>
"""

pt = PromptTemplate(
    input_variables=["context"],
    template=temp
)

prompt_to_LLAMA2 = LLMChain(llm=llm, prompt=pt)

#######------------- Speech2text-------------####

def transcript_audio(audio_file):
    # Initialize the speech recognition pipeline using Whisper
    pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        chunk_length_s=30
    )

    # Transcribe the audio file
    transcript_txt = pipe(audio_file, batch_size=8)["text"]

    # Send transcript through the LLM chain
    result = prompt_to_LLAMA2.run(transcript_txt)

    return result

#######------------- Gradio-------------####

audio_input = gr.Audio(sources="upload", type="filepath")
output_text = gr.Textbox()

iface = gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=output_text,
    title="Business AI Meeting Companion STT + LLaMA 3 Key Points Extractor",
    description="Upload an audio file. The app will transcribe it and summarize key points using IBM Watsonx LLaMA 3."
)

iface.launch(server_name="0.0.0.0", server_port=7860)
