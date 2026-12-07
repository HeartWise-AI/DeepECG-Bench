"""
Fireworks DeepSeek client for LLM-as-a-Judge evaluation.

This module provides a client for interacting with DeepSeek models via Fireworks API,
specifically designed for structured JSON evaluation tasks.
"""

import json
import os
import requests
import time
from typing import Dict, Any, Optional
try:
    from dotenv import load_dotenv
    # Load environment variables
    load_dotenv()
except ImportError:
    # dotenv not available, use os.getenv directly
    pass

class FireworksDeepSeekClient:
    """Client for Fireworks DeepSeek API."""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the client.

        Args:
            api_key: Fireworks API key. If None, loads from FIREWORKS_API_KEY env var.
        """
        self.api_key = api_key or os.getenv("FIREWORKS_API_KEY")
        if not self.api_key:
            raise ValueError("FIREWORKS_API_KEY not found in environment variables")

        self.base_url = "https://api.fireworks.ai/inference/v1/chat/completions"
        self.default_model = os.getenv("JUDGE_MODEL", "accounts/fireworks/models/minimax-m2p5")

        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        })

    def _make_request(self, payload: Dict[str, Any], max_retries: int = 3) -> Dict[str, Any]:
        """Make a request to the Fireworks API with retries.

        Args:
            payload: Request payload
            max_retries: Maximum number of retry attempts

        Returns:
            API response as dictionary

        Raises:
            requests.RequestException: If all retries fail
        """
        for attempt in range(max_retries):
            try:
                response = self.session.post(self.base_url, json=payload, timeout=30)
                response.raise_for_status()
                return response.json()
            except requests.RequestException as e:
                if attempt == max_retries - 1:
                    raise e
                time.sleep(2 ** attempt)  # Exponential backoff

    def chat_json(self, system_prompt: str, user_json: Dict[str, Any],
                  temperature: float = 0.2, max_tokens: int = 4096) -> Dict[str, Any]:
        """Send a chat request expecting JSON response.

        Args:
            system_prompt: System prompt for the model
            user_json: User input as dictionary (will be converted to JSON string)
            temperature: Sampling temperature (default: 0.2 for stability)
            max_tokens: Maximum tokens to generate

        Returns:
            Parsed JSON response from the model

        Raises:
            ValueError: If response is not valid JSON
            requests.RequestException: If API request fails
        """
        # Build messages with strong JSON instruction
        messages = [
            {
                "role": "system",
                "content": f"{system_prompt}\n\nIMPORTANT: You must respond with valid JSON only. Do not include any explanatory text, markdown formatting, or code blocks. Return only the JSON object."
            },
            {
                "role": "user",
                "content": json.dumps(user_json, indent=2)
            }
        ]

        payload = {
            "model": self.default_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1,
            "top_k": 40,
            "presence_penalty": 0,
            "frequency_penalty": 0
        }

        response = self._make_request(payload)

        # Extract and parse JSON from response
        try:
            content = response["choices"][0]["message"]["content"]
            # Clean up any potential markdown formatting
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

            try:
                return json.loads(content)
            except json.JSONDecodeError:
                # Fallback: find JSON array or object via regex
                import re
                # Try array first
                arr_match = re.search(r"\[.*\]", content, re.DOTALL)
                if arr_match:
                    return json.loads(arr_match.group())
                # Try object
                obj_match = re.search(r"\{.*\}", content, re.DOTALL)
                if obj_match:
                    return json.loads(obj_match.group())
                raise
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            raise ValueError(f"Failed to parse JSON response: {e}. Content: {response.get('choices', [{}])[0].get('message', {}).get('content', 'No content')}")

    def chat_with_retries(self, system_prompt: str, user_json: Dict[str, Any],
                         temperature: float = 0.2, num_calls: int = 3) -> Dict[str, Any]:
        """Make multiple calls with slight temperature jitter for self-consistency.

        Args:
            system_prompt: System prompt for the model
            user_json: User input as dictionary
            temperature: Base temperature (will add small jitter)
            num_calls: Number of calls to make

        Returns:
            Dictionary with 'responses' (list of all responses) and 'consensus' (most common response)
        """
        responses = []
        for i in range(num_calls):
            # Add small jitter to temperature
            jittered_temp = temperature + (i * 0.05)
            try:
                response = self.chat_json(system_prompt, user_json, jittered_temp)
                responses.append(response)
            except Exception as e:
                print(f"Warning: Call {i+1} failed: {e}")
                continue

        if not responses:
            raise ValueError("All retry attempts failed")

        # For now, return the first successful response
        # TODO: Implement consensus logic for complex responses
        return {
            "responses": responses,
            "consensus": responses[0] if responses else None
        }


# Global client instance
_client_instance = None

def get_client() -> FireworksDeepSeekClient:
    """Get or create the global client instance."""
    global _client_instance
    if _client_instance is None:
        _client_instance = FireworksDeepSeekClient()
    return _client_instance

def chat_json(system_prompt: str, user_json: Dict[str, Any], temperature: float = 0.2) -> Dict[str, Any]:
    """Convenience function for single JSON chat request."""
    client = get_client()
    return client.chat_json(system_prompt, user_json, temperature)