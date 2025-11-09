from langchain_openai import ChatOpenAI
from config import OPENAI_API_KEY

model = ChatOpenAI(model_name="gpt-4.1", openai_api_key=OPENAI_API_KEY)