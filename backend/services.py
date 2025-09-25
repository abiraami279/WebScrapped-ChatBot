import os
import time
import collections
from urllib.parse import urlparse, urljoin, urlunparse
from bs4 import BeautifulSoup

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.action_chains import ActionChains

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
import numpy as np



def normalize_url(url):
    parsed = urlparse(url)
    normalized = parsed._replace(fragment="", scheme=parsed.scheme.lower(), netloc=parsed.netloc.lower())
    path = normalized.path.rstrip('/')
    normalized = normalized._replace(path=path)
    return urlunparse(normalized)


def html_to_text(html):
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    return text


def crawl_with_hover(start_url="https://www.dotmite.com/", max_pages=None):
    visited_urls = set()
    to_visit_queue = collections.deque([start_url])
    all_htmls = []
    crawled_urls = []

    base_netloc = urlparse(start_url).netloc

    options = Options()
    options.add_argument("--headless=new")
    driver = webdriver.Chrome(options=options)
    actions = ActionChains(driver)

    while to_visit_queue and (max_pages is None or len(visited_urls) < max_pages):
        current_url = to_visit_queue.popleft()
        current_url_norm = normalize_url(current_url)

        if current_url_norm in visited_urls:
            continue
        visited_urls.add(current_url_norm)
        print(f"Crawling: {current_url}")

        try:
            driver.get(current_url)
            time.sleep(2)  

          
            hover_elements = driver.find_elements(By.CSS_SELECTOR, "nav a")
            for elem in hover_elements:
                try:
                    actions.move_to_element(elem).perform()
                    time.sleep(1)
                except:
                    continue

            soup = BeautifulSoup(driver.page_source, "html.parser")
            clean_text = html_to_text(driver.page_source)
            all_htmls.append(clean_text)
            crawled_urls.append(current_url)

            for link_tag in soup.find_all("a", href=True):
                href = link_tag["href"]
                full_url = urljoin(current_url, href)
                full_url_norm = normalize_url(full_url)
                parsed = urlparse(full_url)
                if parsed.netloc == base_netloc and full_url_norm not in visited_urls:
                    to_visit_queue.append(full_url)

        except Exception as e:
            print(f"Failed to crawl {current_url}: {e}")

    driver.quit()
    print("Crawl complete!")

    all_docs = [Document(page_content=text, metadata={"url": url}) for text, url in zip(all_htmls, crawled_urls)]
    return all_docs


def chunk_data(docs, chunk_size=2000, chunk_overlap=300):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(docs)
    return chunks


def embed_and_store_pinecone(chunks, index_name="dotmite", namespace="default"):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [chunk.page_content for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    if index_name not in pc.list_indexes().names():
        print(f"Creating Pinecone index '{index_name}'...")
        pc.create_index(
            name=index_name,
            dimension=embeddings.shape[1],
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )

    index = pc.Index(index_name)

    vectors = [
        (str(i), embeddings[i].tolist(), {"text": chunk.page_content, "url": chunk.metadata.get("url", "")})
        for i, chunk in enumerate(chunks)
    ]

    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        index.upsert(vectors=batch, namespace=namespace)

    print(f"Indexed {len(chunks)} chunks in Pinecone index '{index_name}' under namespace '{namespace}'.")


if __name__ == "__main__":
    docs = crawl_with_hover("https://www.dotmite.com/")
    chunks = chunk_data(docs)
    embed_and_store_pinecone(chunks, index_name="dotmite")
