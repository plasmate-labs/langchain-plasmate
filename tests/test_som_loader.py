"""Tests for PlasmateSOMLLoader."""

import json
from unittest.mock import MagicMock, patch

import pytest

from langchain_plasmate import PlasmateSOMLLoader


@pytest.fixture
def sample_som_response():
    """Sample SOM API response."""
    return {
        "title": "Example Page",
        "som_version": "1.0",
        "compression_ratio": 0.15,
        "html_bytes": 50000,
        "som_bytes": 7500,
        "regions": [
            {
                "label": "Header",
                "elements": [
                    {"type": "h1", "text": "Welcome to Example"},
                ],
            },
            {
                "label": "Main",
                "elements": [
                    {"type": "p", "text": "This is the main content."},
                    {"type": "li", "text": "First item"},
                    {"type": "li", "text": "Second item"},
                ],
            },
        ],
    }


@pytest.fixture
def sample_batch_response(sample_som_response):
    """Sample batch API response."""
    return {
        "results": [
            sample_som_response,
            {
                "title": "Another Page",
                "som_version": "1.0",
                "compression_ratio": 0.20,
                "html_bytes": 30000,
                "som_bytes": 6000,
                "text": "Simple text content from another page.",
            },
        ]
    }


class TestPlasmateSOMLLoaderInit:
    """Tests for loader initialization."""

    def test_init_with_single_url(self):
        """Test initialization with a single URL."""
        loader = PlasmateSOMLLoader(urls=["https://example.com"])
        assert loader.urls == ["https://example.com"]
        assert loader.api_base == "https://cache.plasmate.app"

    def test_init_with_multiple_urls(self):
        """Test initialization with multiple URLs."""
        urls = ["https://example.com", "https://example.org"]
        loader = PlasmateSOMLLoader(urls=urls)
        assert loader.urls == urls

    def test_init_with_api_key(self):
        """Test initialization with API key."""
        loader = PlasmateSOMLLoader(
            urls=["https://example.com"], api_key="test-key"
        )
        assert loader.api_key == "test-key"

    def test_init_with_custom_api_base(self):
        """Test initialization with custom API base."""
        loader = PlasmateSOMLLoader(
            urls=["https://example.com"],
            api_base="https://custom.api.com/",
        )
        assert loader.api_base == "https://custom.api.com"

    def test_init_api_key_from_env(self):
        """Test API key from environment variable."""
        with patch.dict("os.environ", {"PLASMATE_API_KEY": "env-key"}):
            loader = PlasmateSOMLLoader(urls=["https://example.com"])
            assert loader.api_key == "env-key"


class TestTextExtraction:
    """Tests for SOM text extraction."""

    def test_extract_title(self):
        """Test title extraction."""
        loader = PlasmateSOMLLoader(urls=[], api_key="test")
        som_data = {"title": "Test Title"}
        text = loader._extract_text_from_som(som_data)
        assert "# Test Title" in text

    def test_extract_regions(self, sample_som_response):
        """Test region extraction."""
        loader = PlasmateSOMLLoader(urls=[], api_key="test")
        text = loader._extract_text_from_som(sample_som_response)

        assert "# Example Page" in text
        assert "Welcome to Example" in text
        assert "This is the main content." in text
        assert "- First item" in text
        assert "- Second item" in text

    def test_extract_heading_types(self):
        """Test heading type extraction."""
        loader = PlasmateSOMLLoader(urls=[], api_key="test")

        h1_element = {"type": "h1", "text": "Heading 1"}
        assert loader._extract_element_text(h1_element) == "# Heading 1\n"

        h2_element = {"type": "h2", "text": "Heading 2"}
        assert loader._extract_element_text(h2_element) == "## Heading 2\n"

    def test_extract_link(self):
        """Test link extraction."""
        loader = PlasmateSOMLLoader(urls=[], api_key="test")
        link = {"type": "a", "text": "Click here", "href": "https://example.com"}
        text = loader._extract_element_text(link)
        assert text == "[Click here](https://example.com)"

    def test_extract_code(self):
        """Test code extraction."""
        loader = PlasmateSOMLLoader(urls=[], api_key="test")
        code = {"type": "code", "text": "const x = 1"}
        text = loader._extract_element_text(code)
        assert text == "`const x = 1`"

    def test_fallback_to_text_field(self):
        """Test fallback to raw text field."""
        loader = PlasmateSOMLLoader(urls=[], api_key="test")
        som_data = {"text": "Raw text content"}
        text = loader._extract_text_from_som(som_data)
        assert text == "Raw text content"


class TestAPILoading:
    """Tests for API-based loading."""

    @patch("langchain_plasmate.som_loader.requests.get")
    def test_load_single_url_via_api(self, mock_get, sample_som_response):
        """Test loading a single URL via API."""
        mock_response = MagicMock()
        mock_response.json.return_value = sample_som_response
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        loader = PlasmateSOMLLoader(
            urls=["https://example.com"], api_key="test-key"
        )
        docs = list(loader.lazy_load())

        assert len(docs) == 1
        assert "Example Page" in docs[0].page_content
        assert docs[0].metadata["source"] == "https://example.com"
        assert docs[0].metadata["title"] == "Example Page"
        assert docs[0].metadata["compression_ratio"] == 0.15

        mock_get.assert_called_once()
        call_args = mock_get.call_args
        assert "Authorization" in call_args.kwargs["headers"]

    @patch("langchain_plasmate.som_loader.requests.post")
    def test_load_multiple_urls_via_batch(self, mock_post, sample_batch_response):
        """Test loading multiple URLs via batch API."""
        mock_response = MagicMock()
        mock_response.json.return_value = sample_batch_response
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        loader = PlasmateSOMLLoader(
            urls=["https://example.com", "https://example.org"],
            api_key="test-key",
        )
        docs = list(loader.lazy_load())

        assert len(docs) == 2
        assert docs[0].metadata["title"] == "Example Page"
        assert docs[1].metadata["title"] == "Another Page"

        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args.kwargs["json"]["urls"] == [
            "https://example.com",
            "https://example.org",
        ]


class TestCLIFallback:
    """Tests for CLI fallback loading."""

    @patch("langchain_plasmate.som_loader.shutil.which")
    def test_cli_not_found_raises_error(self, mock_which):
        """Test error when CLI not found and no API key."""
        mock_which.return_value = None

        loader = PlasmateSOMLLoader(urls=["https://example.com"])

        with pytest.raises(RuntimeError, match="plasmate.*CLI not found"):
            list(loader.lazy_load())

    @patch("langchain_plasmate.som_loader.subprocess.run")
    @patch("langchain_plasmate.som_loader.shutil.which")
    def test_load_via_cli(self, mock_which, mock_run, sample_som_response):
        """Test loading via CLI fallback."""
        mock_which.return_value = "/usr/local/bin/plasmate"
        mock_run.return_value = MagicMock(
            stdout=json.dumps(sample_som_response),
            returncode=0,
        )

        loader = PlasmateSOMLLoader(urls=["https://example.com"])
        docs = list(loader.lazy_load())

        assert len(docs) == 1
        assert docs[0].metadata["title"] == "Example Page"

        mock_run.assert_called_once()
        call_args = mock_run.call_args[0][0]
        assert "plasmate" in call_args[0]
        assert "fetch" in call_args
        assert "https://example.com" in call_args


class TestDocumentMetadata:
    """Tests for document metadata."""

    def test_metadata_fields(self, sample_som_response):
        """Test all metadata fields are present."""
        loader = PlasmateSOMLLoader(urls=[], api_key="test")
        doc = loader._som_to_document(sample_som_response, "https://example.com")

        assert doc.metadata["source"] == "https://example.com"
        assert doc.metadata["title"] == "Example Page"
        assert doc.metadata["som_version"] == "1.0"
        assert doc.metadata["compression_ratio"] == 0.15
        assert doc.metadata["html_bytes"] == 50000
        assert doc.metadata["som_bytes"] == 7500

    def test_missing_metadata_defaults(self):
        """Test default values for missing metadata."""
        loader = PlasmateSOMLLoader(urls=[], api_key="test")
        doc = loader._som_to_document({}, "https://example.com")

        assert doc.metadata["source"] == "https://example.com"
        assert doc.metadata["title"] == ""
        assert doc.metadata["som_version"] == ""
        assert doc.metadata["compression_ratio"] == 0
        assert doc.metadata["html_bytes"] == 0
        assert doc.metadata["som_bytes"] == 0
