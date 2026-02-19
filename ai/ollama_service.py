import requests
import json
import logging
from typing import Dict, Any
import subprocess
import os

logger = logging.getLogger(__name__)

class OllamaService:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2"):
        """
        Initialize Ollama service
        """
        self.base_url = base_url
        self.model = model
        self.api_url = f"{base_url}/api/generate"
    
    def check_ollama_running(self) -> bool:
        """Check if Ollama is running and model is available"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [model['name'] for model in models]
                return any(self.model in name for name in model_names)
            return False
        except Exception as e:
            logger.error(f"Error checking Ollama status: {e}")
            return False
    
    def generate_response(self, prompt: str) -> str:
        """
        Interface with Ollama using HTTP API
        """
        if not self.check_ollama_running():
            raise RuntimeError(f"Ollama is not running or model {self.model} is not available")
        
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False
            }
            
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get('response', '').strip()
            else:
                logger.error(f"Ollama API error: {response.status_code}, {response.text}")
                raise Exception(f"Ollama API error: {response.status_code}")
                
        except Exception as e:
            logger.error(f"Error generating response from Ollama: {e}")
            raise
    
    def create_msl_prompt(self, context_summaries: list, user_question: str) -> str:
        """
        Create a structured prompt for MSL recommendation
        """
        context_text = "\n".join([f"- {summary}" for summary in context_summaries])
        
        prompt = f"""Context:
{context_text}

User Question:
{user_question}

Instructions:
Based on the context provided, suggest a suitable Minimum Stock Level (MSL) and justify it briefly. 
Consider the following factors:
1. Recent usage patterns and trends
2. Peak demand periods
3. Safety buffer for unexpected demand
4. Operational efficiency

Please provide your response in the following format:
MSL: [number]
Explanation: [brief justification]

Response:"""
        
        return prompt
    
    def parse_msl_response(self, response: str) -> Dict[str, Any]:
        """
        Parse the LLM response to extract MSL and explanation
        """
        try:
            lines = response.strip().split('\n')
            msl = None
            explanation = ""
            
            for line in lines:
                if line.lower().startswith('msl:'):
                    # Extract number from MSL line
                    msl_text = line.split(':', 1)[1].strip()
                    try:
                        msl = int(''.join(filter(str.isdigit, msl_text)))
                    except:
                        msl = None
                elif line.lower().startswith('explanation:'):
                    explanation = line.split(':', 1)[1].strip()
                elif explanation and line.strip():
                    # Continue explanation if it spans multiple lines
                    explanation += " " + line.strip()
            
            # Fallback parsing if structured format not followed
            if msl is None:
                import re
                numbers = re.findall(r'\b\d+\b', response)
                if numbers:
                    msl = int(numbers[0])
            
            if not explanation:
                explanation = response.strip()
            
            return {
                "msl": msl,
                "explanation": explanation
            }
            
        except Exception as e:
            logger.error(f"Error parsing MSL response: {e}")
            return {
                "msl": None,
                "explanation": response.strip()
            }

# Global Ollama service instance
ollama_service = OllamaService()
