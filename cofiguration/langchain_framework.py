import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_azure_ai.chat_models import AzureAIOpenAIApiChatModel
from langchain_openai import AzureOpenAIEmbeddings
from azure.identity import DefaultAzureCredential
from langchain.agents import create_agent
from langchain_core.tools import tool

# from cofiguration.proxy_util import get_authenticated_clients
load_dotenv()

def get_llm(temperature=.7, max_completion_tokens=1024):
    

    llm_provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if llm_provider == "azure":
        from core import get_authenticated_clients
        custom_sync_client, custom_async_client = get_authenticated_clients(
            proxy_url= str(os.getenv("PROXY_URL")),
            timeout=45.0  # Adjust this value based on how complex your agent tasks are
        )
        common_kwargs = {
            "model": os.getenv("LLM_MODEL", "gpt-4o"),
            "temperature": temperature,
            "verbose": True,
            "http_client":custom_sync_client,          # Standard LangChain execution path (.invoke)
            "http_async_client":custom_async_client, # LangGraph streaming runtime execution path
            "http_socket_options":(),
            "max_completion_tokens": max_completion_tokens,
        }
        if os.getenv("AZURE_CREDENTIAL") == 'default':
            llm = AzureAIOpenAIApiChatModel(
                project_endpoint=os.getenv("AZURE_RESOURCE_ENDPOINT"),
                credential = DefaultAzureCredential(exclude_environment_credential=True, exclude_managed_identity_credential=True),
                **common_kwargs,
            )
        else:
            llm = AzureAIOpenAIApiChatModel(
                endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                credential=os.getenv("AZURE_OPENAI_API_KEY"),
                **common_kwargs,
            )
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or not api_key.startswith("sk-proj"):
            raise ValueError("OPENAI_API_KEY not set! Copy .env.example to .env and add your key.")
            sys.exit(1)
        llm = ChatOpenAI(
            model=os.getenv("LLM_MODEL", "gpt-4o"),
            temperature=temperature,
            verbose=True,
        )

    return llm

def get_agent(tools=None, system_prompt=None,debug=False,response_format=None,temperature=.7, max_completion_tokens=1024):
    """
    Creates and returns an agent using the configured LLM.

    tools: LangChain tools available to the agent.
    system_prompt: Optional instructions for the agent.
    """
    llm = get_llm(temperature,max_completion_tokens)

    if llm is None:
        raise RuntimeError(
            "get_llm() returned None. Check LLM_PROVIDER and ensure every "
            "provider branch in get_llm() returns a valid chat-model instance."
        )

    return create_agent(
        model=llm,
        tools=tools or [],
        system_prompt=system_prompt or "You are a helpful assistant.",
        debug=debug,
        response_format=response_format
    )

def get_embedding_llm():
    """Return an embedding model instance connected to Azure OpenAI."""

    # Securely retrieve endpoints and keys from your environment variables
    azure_endpoint = os.getenv("AZURE_RESOURCE_ENDPOINT")#, "https://azure.com")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")#, "your-actual-azure-api-key")

    print("Returning AzureOpenAIEmbeddings")
    return AzureOpenAIEmbeddings(
        azure_deployment=os.getenv("TEXT_EMBEDDING_MODEL"),      # The name of your model deployment in Azure
        azure_endpoint=azure_endpoint,    # The base URL (LangChain automatically appends /openai/v1)
        api_key=api_key,                  # Your project API key
        api_version="2024-02-01"          # Standard stable Azure API version
    )
