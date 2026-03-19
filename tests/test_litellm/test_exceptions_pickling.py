"""
Tests for exception pickling and serialization.

These tests verify that litellm exception classes can survive a pickle/cloudpickle 
roundtrip. Prior to the __reduce__ fix (Issue #24136), pickle.loads() would raise a TypeError 
because the __init__ methods required positional arguments (message, model, llm_provider)
that the pickle protocol didn't preserve during deserialization.

This is critical for task queues (Celery, Dramatiq), multiprocessing, and distributed tracing.
"""

import pickle
import pytest
import httpx

from litellm.exceptions import (
    APIError,
    AuthenticationError,
    BadRequestError,
    ContextWindowExceededError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
    APIConnectionError,
    UnprocessableEntityError,
)


class TestExceptionPickling:
    """Test that LiteLLM exception classes can be safely pickled and unpickled."""

    @pytest.mark.parametrize(
        "exc_class, kwargs",
        [
            (RateLimitError, {"message": "rate limited", "model": "gpt-4", "llm_provider": "openai"}),
            (AuthenticationError, {"message": "auth failed", "model": "gpt-4", "llm_provider": "openai"}),
            (BadRequestError, {"message": "bad request", "model": "gpt-4", "llm_provider": "openai"}),
            (Timeout, {"message": "timeout", "model": "gpt-4", "llm_provider": "openai"}),
            (ServiceUnavailableError, {"message": "service down", "model": "gpt-4", "llm_provider": "openai"}),
            (APIError, {"status_code": 500, "message": "api error", "model": "gpt-4", "llm_provider": "openai"}),
            (ContextWindowExceededError, {"message": "context exceeded", "model": "gpt-4", "llm_provider": "openai"}),
            (APIConnectionError, {"message": "connection lost", "model": "gpt-4", "llm_provider": "openai"}),
            (UnprocessableEntityError, {"message": "unprocessable", "model": "gpt-4", "llm_provider": "openai", "response": httpx.Response(422, request=httpx.Request("POST", "https://api.openai.com/v1"))}),
        ]
    )
    def test_standard_exceptions_pickle_roundtrip(self, exc_class, kwargs):
        """
        Test that standard exception classes can be pickled and unpickled without 
        raising TypeError for missing positional arguments.
        """
        # Arrange: Create the exception instance
        original_exc = exc_class(**kwargs)
        
        # Act: Serialize and Deserialize using pickle
        try:
            pickled_data = pickle.dumps(original_exc)
            loaded_exc = pickle.loads(pickled_data)
        except TypeError as e:
            pytest.fail(f"The pickling fix failed for {exc_class.__name__}. TypeError raised: {e}")
        except Exception as e:
            pytest.fail(f"Unexpected error during pickling of {exc_class.__name__}: {e}")
            
        # Assert: Verify the reconstructed object is correct
        assert isinstance(loaded_exc, exc_class)
        
        # litellm prefixes messages, e.g. "litellm.RateLimitError: rate limited"
        # so we check if our original string is inside the restored message property
        assert kwargs["message"] in loaded_exc.message
        
        # Verify provider and model properties were correctly reconstructed
        assert getattr(loaded_exc, "model", None) == kwargs.get("model")
        assert getattr(loaded_exc, "llm_provider", None) == kwargs.get("llm_provider")
        
        # Verify the standard Exception args tuple was restored properly
        assert len(loaded_exc.args) > 0
        assert loaded_exc.args[0] == original_exc.message

    def test_exception_with_response_pickle(self):
        """
        Test that exceptions containing httpx.Response objects can be pickled correctly.
        """
        # Arrange
        mock_response = httpx.Response(
            status_code=400,
            headers={"x-request-id": "req-abc123"},
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )
        
        original_exc = BadRequestError(
            message="bad request with complex response",
            model="gpt-4",
            llm_provider="azure",
            response=mock_response
        )
        
        # Act
        try:
            pickled_data = pickle.dumps(original_exc)
            loaded_exc = pickle.loads(pickled_data)
        except TypeError as e:
            pytest.fail(f"Failed to load BadRequestError from pickle. TypeError: {e}")
        
        # Assert
        assert isinstance(loaded_exc, BadRequestError)
        assert "bad request with complex response" in loaded_exc.message
        assert loaded_exc.status_code == 400
        
        # Verify the response property survived (httpx objects can be tricky with pickle)
        assert hasattr(loaded_exc, "response")
        assert loaded_exc.response is not None
        assert loaded_exc.response.status_code == 400


if __name__ == "__main__":
    # Run tests for manual verification
    tester = TestExceptionPickling()
    print("Testing RateLimitError roundtrip...")
    tester.test_standard_exceptions_pickle_roundtrip(
        RateLimitError, 
        {"message": "rate limited", "model": "gpt-4", "llm_provider": "openai"}
    )
    print("Testing complex response pickling...")
    tester.test_exception_with_response_pickle()
    print("All tests passed!")