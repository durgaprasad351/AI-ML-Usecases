"""
LLM Provider implementations using LangChain.
Supports OpenAI, Anthropic Claude, and Google Gemini.
"""

from typing import Dict, Any, Optional, List
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import BaseMessage, HumanMessage, SystemMessage
from langchain.callbacks.base import BaseCallbackHandler
from loguru import logger
import asyncio
from tenacity import retry, stop_after_attempt, wait_exponential


class LLMProvider:
    """Base class for LLM providers."""
    
    def __init__(self, name: str, model: str, **kwargs):
        self.name = name
        self.model = model
        self.kwargs = kwargs
        self.llm = None
        
    def initialize(self):
        """Initialize the LLM provider."""
        raise NotImplementedError
        
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    async def generate_response(self, messages: List[BaseMessage], **kwargs) -> str:
        """Generate response from the LLM."""
        raise NotImplementedError
        
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "name": self.name,
            "model": self.model,
            "provider": self.__class__.__name__
        }


class OpenAIProvider(LLMProvider):
    """OpenAI GPT provider."""
    
    def __init__(self, api_key: str, model: str = "gpt-4-turbo-preview", **kwargs):
        super().__init__("OpenAI", model, **kwargs)
        self.api_key = api_key
        
    def initialize(self):
        """Initialize OpenAI provider."""
        try:
            self.llm = ChatOpenAI(
                openai_api_key=self.api_key,
                model_name=self.model,
                temperature=0.7,
                max_tokens=4000,
                **self.kwargs
            )
            logger.info(f"Initialized OpenAI provider with model: {self.model}")
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI provider: {e}")
            raise
            
    async def generate_response(self, messages: List[BaseMessage], **kwargs) -> str:
        """Generate response using OpenAI."""
        try:
            if not self.llm:
                self.initialize()
                
            response = await self.llm.agenerate([messages])
            return response.generations[0][0].text
        except Exception as e:
            logger.error(f"OpenAI generation failed: {e}")
            raise


class AnthropicProvider(LLMProvider):
    """Anthropic Claude provider."""
    
    def __init__(self, api_key: str, model: str = "claude-3-sonnet-20240229", **kwargs):
        super().__init__("Anthropic", model, **kwargs)
        self.api_key = api_key
        
    def initialize(self):
        """Initialize Anthropic provider."""
        try:
            self.llm = ChatAnthropic(
                anthropic_api_key=self.api_key,
                model_name=self.model,
                temperature=0.7,
                max_tokens=4000,
                **self.kwargs
            )
            logger.info(f"Initialized Anthropic provider with model: {self.model}")
        except Exception as e:
            logger.error(f"Failed to initialize Anthropic provider: {e}")
            raise
            
    async def generate_response(self, messages: List[BaseMessage], **kwargs) -> str:
        """Generate response using Anthropic."""
        try:
            if not self.llm:
                self.initialize()
                
            response = await self.llm.agenerate([messages])
            return response.generations[0][0].text
        except Exception as e:
            logger.error(f"Anthropic generation failed: {e}")
            raise


class GoogleProvider(LLMProvider):
    """Google Gemini provider."""
    
    def __init__(self, api_key: str, model: str = "gemini-pro", **kwargs):
        super().__init__("Google", model, **kwargs)
        self.api_key = api_key
        
    def initialize(self):
        """Initialize Google provider."""
        try:
            self.llm = ChatGoogleGenerativeAI(
                google_api_key=self.api_key,
                model_name=self.model,
                temperature=0.7,
                max_output_tokens=4000,
                **self.kwargs
            )
            logger.info(f"Initialized Google provider with model: {self.model}")
        except Exception as e:
            logger.error(f"Failed to initialize Google provider: {e}")
            raise
            
    async def generate_response(self, messages: List[BaseMessage], **kwargs) -> str:
        """Generate response using Google Gemini."""
        try:
            if not self.llm:
                self.initialize()
                
            response = await self.llm.agenerate([messages])
            return response.generations[0][0].text
        except Exception as e:
            logger.error(f"Google generation failed: {e}")
            raise


class ProviderFactory:
    """Factory class for creating LLM providers."""
    
    @staticmethod
    def create_provider(provider_type: str, api_key: str, model: str, **kwargs) -> LLMProvider:
        """Create a provider instance."""
        providers = {
            "openai": OpenAIProvider,
            "anthropic": AnthropicProvider,
            "google": GoogleProvider
        }
        
        if provider_type.lower() not in providers:
            raise ValueError(f"Unsupported provider: {provider_type}")
            
        return providers[provider_type.lower()](api_key, model, **kwargs)
    
    @staticmethod
    def create_all_providers(config) -> Dict[str, LLMProvider]:
        """Create all available providers."""
        providers = {}
        
        try:
            providers["openai"] = ProviderFactory.create_provider(
                "openai", 
                config.openai_api_key, 
                config.openai_model
            )
        except Exception as e:
            logger.warning(f"Failed to create OpenAI provider: {e}")
            
        try:
            providers["anthropic"] = ProviderFactory.create_provider(
                "anthropic", 
                config.anthropic_api_key, 
                config.anthropic_model
            )
        except Exception as e:
            logger.warning(f"Failed to create Anthropic provider: {e}")
            
        try:
            providers["google"] = ProviderFactory.create_provider(
                "google", 
                config.google_api_key, 
                config.google_model
            )
        except Exception as e:
            logger.warning(f"Failed to create Google provider: {e}")
            
        return providers
