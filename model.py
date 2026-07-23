from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import YouTubeTranscriptApi 
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnableParallel , RunnablePassthrough , RunnableLambda
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
embedding = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

model = init_chat_model(model = 'llama-3.3-70b-versatile' , model_provider ='groq' , temperature = 0.2)


def load_youtube_transcript(video_id: str, languages=["hi"]) -> Document:
    ytt_api = YouTubeTranscriptApi()
    fetched = ytt_api.fetch(video_id, languages=languages)

    full_text = " ".join(snippet.text for snippet in fetched)

    return Document(
        page_content=full_text,
        metadata={"source": f"https://www.youtube.com/watch?v={video_id}", "video_id": video_id}
    )

doc = load_youtube_transcript('J5_-l7WIO_w')




splitter = RecursiveCharacterTextSplitter(chunk_size = 1000 , chunk_overlap = 200)
chunks = splitter.split_documents([doc])

vector_store = FAISS.from_documents(chunks , embedding)



retriever = vector_store.as_retriever(search_kwargs={'k' :4})


def format_docs(retrieved_docs):
    content_text = '\n\n'.join(doc.page_content for doc in retrieved_docs)
    return content_text


prompt1 = ChatPromptTemplate.from_messages([
    ('system', """You are a translator. Based on this transcript sample:
{context}

Translate the user's query into the same language as the transcript.
Output ONLY the translated query, nothing else."""),
    ('human', '{question}')
    ])

prompt2 = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a helpful assistant.

The context may be in Hindi.
The user's question may be in another language.

Always answer in the SAME language as the user's question.

Context:
{context}
"""
    ),
    ("human", "{question}")
])

translation = prompt1 | model | StrOutputParser() 

def translate_retrieve(question :str) -> str:
    translated_query = translation.invoke({
        'question': question,
        'context': doc.page_content[:1000]   
    })
    
    
    retrieved_docs = retriever.invoke(translated_query)
    return format_docs(retrieved_docs)
    



chain1 = RunnableParallel({
   'context': RunnableLambda(translate_retrieve),
    'question': RunnablePassthrough()
})
import time
time.sleep(2)
chain2 = chain1 | prompt2 | model | StrOutputParser()

question = 'what is retriever'
response = chain2.invoke(question)
print(response)
