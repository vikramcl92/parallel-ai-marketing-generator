from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
import gradio as gr

# Load local LLM
llm = ChatOllama(model="llama3")

# State Definition
class State(TypedDict):
    product: str
    audience: str
    goal: str
    email_campaign: str
    google_ads: str
    linkedin_post: str
    instagram_caption: str
    seo_metadata: str
    final_campaign: str


# Email Agent
def generate_email(state: State):

    prompt = f"""
Create a marketing email campaign.

Product: {state['product']}
Audience: {state['audience']}
Goal: {state['goal']}

Limit:
Subject line max 60 characters
Body max 200 words
"""

    response = llm.invoke(prompt)

    return {"email_campaign": response.content}


# Google Ads Agent
def generate_google_ads(state: State):

    prompt = f"""
Create Google Ads copy.

Product: {state['product']}
Audience: {state['audience']}
Goal: {state['goal']}

STRICT LIMITS
5 Headlines (max 30 characters)
3 Descriptions (max 90 characters)
"""

    response = llm.invoke(prompt)

    return {"google_ads": response.content}


# LinkedIn Agent
def generate_linkedin(state: State):

    prompt = f"""
Create LinkedIn post.

Product: {state['product']}
Audience: {state['audience']}
Goal: {state['goal']}

Max 300 characters
Professional tone
"""

    response = llm.invoke(prompt)

    return {"linkedin_post": response.content}


# Instagram Agent
def generate_instagram(state: State):

    prompt = f"""
Create Instagram caption.

Product: {state['product']}
Audience: {state['audience']}
Goal: {state['goal']}

Max 150 characters
Include 5 hashtags
"""

    response = llm.invoke(prompt)

    return {"instagram_caption": response.content}


# SEO Agent
def generate_seo(state: State):

    prompt = f"""
Generate SEO metadata.

Product: {state['product']}
Audience: {state['audience']}

Meta title max 60 characters
Meta description max 160 characters
10 keywords
"""

    response = llm.invoke(prompt)

    return {"seo_metadata": response.content}


# Aggregator
def aggregator(state: State):

    campaign = f"""
========== AI MARKETING CAMPAIGN ==========

Product: {state['product']}
Audience: {state['audience']}
Goal: {state['goal']}

EMAIL CAMPAIGN
{state['email_campaign']}

GOOGLE ADS
{state['google_ads']}

LINKEDIN POST
{state['linkedin_post']}

INSTAGRAM CAPTION
{state['instagram_caption']}

SEO METADATA
{state['seo_metadata']}
"""

    return {"final_campaign": campaign}


# Build Graph
graph = StateGraph(State)

graph.add_node("email_agent", generate_email)
graph.add_node("google_ads_agent", generate_google_ads)
graph.add_node("linkedin_agent", generate_linkedin)
graph.add_node("instagram_agent", generate_instagram)
graph.add_node("seo_agent", generate_seo)
graph.add_node("aggregator", aggregator)

# Parallel execution
graph.add_edge(START, "email_agent")
graph.add_edge(START, "google_ads_agent")
graph.add_edge(START, "linkedin_agent")
graph.add_edge(START, "instagram_agent")
graph.add_edge(START, "seo_agent")

# Merge
graph.add_edge("email_agent", "aggregator")
graph.add_edge("google_ads_agent", "aggregator")
graph.add_edge("linkedin_agent", "aggregator")
graph.add_edge("instagram_agent", "aggregator")
graph.add_edge("seo_agent", "aggregator")

graph.add_edge("aggregator", END)

workflow = graph.compile()


# Function used by Gradio
def run_campaign(product, audience, goal):

    result = workflow.invoke(
        {
            "product": product,
            "audience": audience,
            "goal": goal
        }
    )

    return result["final_campaign"]


# Gradio UI
interface = gr.Interface(
    fn=run_campaign,
    inputs=[
        gr.Textbox(label="Product Name"),
        gr.Textbox(label="Audience"),
        gr.Textbox(label="Marketing Goal")
    ],
    outputs=gr.Textbox(label="Generated Campaign", lines=30),
    title="AI Marketing Campaign Generator",
    description="Parallel AI Marketing Generator using LangGraph + Ollama"
)

interface.launch()