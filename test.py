# from langchain.chat_models import init_chat_model
# from dotenv import load_dotenv

# load_dotenv()

# model = init_chat_model(model = 'llama-3.3-70b-versatile' , model_provider ='groq')

# response = model.invoke('hello')
# print(response.text)

# import requests

# try:
#     r = requests.get("https://www.youtube.com", timeout=10)
#     print(r.status_code)
# except Exception as e:
#     print(type(e).__name__)
#     print(e)
    
from youtube_transcript_api import YouTubeTranscriptApi

api = YouTubeTranscriptApi()

try:
    transcript = api.fetch("J5_-l7WIO_w", languages=["hi"])
    print("Success")
    print(transcript[0].text)
except Exception as e:
    print(type(e).__name__)
    print(e)