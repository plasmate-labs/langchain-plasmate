"""Plasmate SOM document loader for LangChain."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Any, Iterator, Optional

import requests
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document


class PlasmateSOMLLoader(BaseLoader):
    """Load web pages as Structured Object Model (SOM) documents via Plasmate.

    This loader fetches web pages and converts them to a clean, structured text
    representation using the Plasmate SOM format. It can use either the Plasmate
    Cache API or fall back to the local `plasmate` CLI tool.

    Example:
        .. code-block:: python

            from langchain_plasmate import PlasmateSOMLLoader

            # Using API key
            loader = PlasmateSOMLLoader(
                urls=["https://example.com"],
                api_key="your-api-key"
            )
            docs = loader.load()

            # Using local CLI fallback
            loader = PlasmateSOMLLoader(urls=["https://example.com"])
            docs = loader.load()
    """

    def __init__(
        self,
        urls: list[str],
        api_key: Optional[str] = None,
        api_base: str = "https://cache.plasmate.app",
    ) -> None:
        """Initialize the Plasmate SOM loader.

        Args:
            urls: List of URLs to load.
            api_key: Plasmate API key. If not provided, will try PLASMATE_API_KEY
                environment variable, then fall back to local CLI.
            api_base: Base URL for the Plasmate Cache API.
        """
        self.urls = urls
        self.api_key = api_key or os.environ.get("PLASMATE_API_KEY")
        self.api_base = api_base.rstrip("/")

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load documents from URLs.

        Yields:
            Document objects containing the SOM text content and metadata.
        """
        if self.api_key:
            # Use batch endpoint for efficiency when API key is available
            yield from self._load_via_api()
        else:
            # Fall back to local CLI
            yield from self._load_via_cli()

    def _load_via_api(self) -> Iterator[Document]:
        """Load documents using the Plasmate Cache API."""
        headers = {"Authorization": f"Bearer {self.api_key}"}

        if len(self.urls) == 1:
            # Single URL - use simple endpoint
            response = requests.get(
                f"{self.api_base}/v1/som",
                params={"url": self.urls[0]},
                headers=headers,
                timeout=60,
            )
            response.raise_for_status()
            data = response.json()
            yield self._som_to_document(data, self.urls[0])
        else:
            # Multiple URLs - use batch endpoint
            response = requests.post(
                f"{self.api_base}/v1/som/batch",
                json={"urls": self.urls},
                headers=headers,
                timeout=120,
            )
            response.raise_for_status()
            results = response.json()

            for url, data in zip(self.urls, results.get("results", [])):
                if data.get("error"):
                    # Skip failed URLs but log them
                    continue
                yield self._som_to_document(data, url)

    def _load_via_cli(self) -> Iterator[Document]:
        """Load documents using the local plasmate CLI."""
        plasmate_path = shutil.which("plasmate")
        if not plasmate_path:
            raise RuntimeError(
                "No API key provided and 'plasmate' CLI not found. "
                "Either set PLASMATE_API_KEY environment variable or "
                "install plasmate: npm install -g plasmate"
            )

        for url in self.urls:
            try:
                result = subprocess.run(
                    [plasmate_path, "fetch", url, "--format", "json"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=True,
                )
                data = json.loads(result.stdout)
                yield self._som_to_document(data, url)
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"plasmate fetch failed for {url}: {e.stderr}") from e
            except subprocess.TimeoutExpired as e:
                raise RuntimeError(f"plasmate fetch timed out for {url}") from e

    def _som_to_document(self, som_data: dict[str, Any], source_url: str) -> Document:
        """Convert SOM data to a LangChain Document.

        Args:
            som_data: The SOM response data.
            source_url: The original URL.

        Returns:
            A Document with formatted text content and metadata.
        """
        # Extract text content from SOM structure
        content = self._extract_text_from_som(som_data)

        # Build metadata
        metadata = {
            "source": source_url,
            "title": som_data.get("title", ""),
            "som_version": som_data.get("som_version", som_data.get("version", "")),
            "compression_ratio": som_data.get("compression_ratio", 0),
            "html_bytes": som_data.get("html_bytes", 0),
            "som_bytes": som_data.get("som_bytes", 0),
        }

        return Document(page_content=content, metadata=metadata)

    def _extract_text_from_som(self, som_data: dict[str, Any]) -> str:
        """Extract readable text from SOM structure.

        Args:
            som_data: The SOM response data.

        Returns:
            Formatted text representation of the page content.
        """
        parts: list[str] = []

        # Add title if present
        title = som_data.get("title")
        if title:
            parts.append(f"# {title}\n")

        # Process regions/elements
        regions = som_data.get("regions", [])
        for region in regions:
            region_text = self._extract_region_text(region)
            if region_text:
                parts.append(region_text)

        # Process top-level elements if no regions
        elements = som_data.get("elements", [])
        for element in elements:
            element_text = self._extract_element_text(element)
            if element_text:
                parts.append(element_text)

        # Fall back to raw text field if available
        if not parts or (len(parts) == 1 and parts[0].startswith("# ")):
            raw_text = som_data.get("text", som_data.get("content", ""))
            if raw_text:
                parts.append(raw_text)

        return "\n".join(parts).strip()

    def _extract_region_text(self, region: dict[str, Any], depth: int = 0) -> str:
        """Extract text from a SOM region.

        Args:
            region: The region data.
            depth: Current nesting depth for formatting.

        Returns:
            Formatted text from the region.
        """
        parts: list[str] = []

        # Region label/heading
        label = region.get("label", region.get("role", ""))
        if label and label.lower() not in ("main", "root", "body"):
            heading_level = min(depth + 2, 6)
            parts.append(f"{'#' * heading_level} {label}\n")

        # Region text content
        text = region.get("text", "")
        if text:
            parts.append(text)

        # Process child elements
        elements = region.get("elements", [])
        for element in elements:
            element_text = self._extract_element_text(element, depth + 1)
            if element_text:
                parts.append(element_text)

        # Process nested regions
        children = region.get("regions", region.get("children", []))
        for child in children:
            child_text = self._extract_region_text(child, depth + 1)
            if child_text:
                parts.append(child_text)

        return "\n".join(parts)

    def _extract_element_text(self, element: dict[str, Any], depth: int = 0) -> str:
        """Extract text from a SOM element.

        Args:
            element: The element data.
            depth: Current nesting depth for formatting.

        Returns:
            Formatted text from the element.
        """
        element_type = element.get("type", element.get("tag", ""))
        text = element.get("text", element.get("content", ""))

        if not text:
            # Check for nested text in children
            children = element.get("children", [])
            child_texts = []
            for child in children:
                if isinstance(child, dict):
                    child_text = self._extract_element_text(child, depth)
                    if child_text:
                        child_texts.append(child_text)
                elif isinstance(child, str):
                    child_texts.append(child)
            text = " ".join(child_texts)

        if not text:
            return ""

        # Format based on element type
        if element_type in ("h1", "heading1"):
            return f"# {text}\n"
        elif element_type in ("h2", "heading2"):
            return f"## {text}\n"
        elif element_type in ("h3", "heading3"):
            return f"### {text}\n"
        elif element_type in ("h4", "heading4", "h5", "heading5", "h6", "heading6"):
            return f"#### {text}\n"
        elif element_type in ("li", "list-item"):
            return f"- {text}"
        elif element_type in ("a", "link"):
            href = element.get("href", element.get("url", ""))
            if href:
                return f"[{text}]({href})"
            return text
        elif element_type in ("code", "pre"):
            return f"`{text}`"
        elif element_type == "blockquote":
            return f"> {text}"
        else:
            return text
