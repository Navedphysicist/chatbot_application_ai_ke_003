from fastapi import FastAPI
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

app = FastAPI(
    title="Simple AI Chatbot API",
    description="An AI Chatbot API useing Langgraph & Fastapi",
    version="1.0.0"
)

@app.get("/")
def root():
    return {"message": "AI Chatbot is running..."}

load_dotenv()

def initialize_chat():
    
    try:
    
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash",temperature=0.7)

        class ChatBotState(TypedDict):
            messages : Annotated[list,add_messages]
            
        def chat(state:ChatBotState)->ChatBotState:
            messages = state["messages"]
            response = llm.invoke(messages)
            return {"messages": [response]}

        graph = StateGraph(ChatBotState)
        graph.add_node("chat",chat)
        graph.add_edge(START,"chat")
        graph.add_edge("chat",END)
        
        conn = sqlite3.connect("memory.db",check_same_thread=False)
        memory  = SqliteSaver(conn)

        workflow = graph.compile(checkpointer=memory)
        
        return workflow
    except Exception as e:
        print(f"Error in initializing chatbot: {e}")
        return None

config = {
    "configurable": {
        "thread_id": "1"
    }
}


chatbot = initialize_chat()

class ChatRequest(BaseModel):
    question: str

@app.post("/chat",tags=["Chatbot"])
def chat_endpoint(payload:ChatRequest):
    
    if not payload.question.strip():
        return {"Error: Question is required to get the answer"}
    
    if chatbot is None:
        return {"Error: AI Service is not running..."}
    
    result = chatbot.invoke({"messages":payload.question },config=config)
    
    return {"response": result["messages"][-1].content}