from typing import List, Dict, Set
import requests
import argparse
from pathlib import Path
from dotenv import load_dotenv
import os
import re

STOP_SESSION_WORDS = {'exit', 'quit', 'bye'}

TOKENIZATION_STOP_WORDS = {"the", "is", "a", "an", "how", "can", "i", "to", "of"}


def tokenize(text: str) -> Set[str]:
        words = re.findall(r"[a-z0-9/]+", text.lower())
        return {word for word in words if word not in TOKENIZATION_STOP_WORDS }

class QARetriever:
    def __init__(self, corpus: Dict[str, Dict]) -> None:
        self.corpus = corpus

    ## Word overlap between question and corpus elements. 
    ## I won't implement TFIDF - Term Frequency/Document Frequency by hand :P.
    def retrieve_top_k(self, question: str, k: int) -> List[str]:
        scored_results = []
        question_tokenized = tokenize(question)

        for statement_id in self.corpus.keys():
            statement_tokens = self.corpus[statement_id]["tokenized_statement"]
            score = len(question_tokenized & statement_tokens)

            scored_results.append({
                "score": score,
                "statement": self.corpus[statement_id]["original_statement"]
            })

        scored_results.sort(key=lambda x: x["score"], reverse=True)

        return [result["statement"] for result in scored_results[:k]]



    
class ModelClient:
    def __init__(self, system_prompt: str, model_endpoint_config: Dict, ):
        self.system_prompt = system_prompt
        self.base_url = model_endpoint_config["base_url"]
        self.model = model_endpoint_config["model_id"]

    def question_answering(self, question, context) -> str:
        # call query_model with system_prompt, question and context
        context_text = "\n\n".join(context)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion:\n{question}"}
        ]
        return self.query_model(messages)

    def query_model(self, messages: List[Dict]) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 500,
        }

        response = requests.post(url, json=payload)
        response.raise_for_status()

        response_json = response.json()
        return response_json["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--system-prompt-file", default="system_prompt.txt")
    parser.add_argument("--corpus-file", default="devcolorfaq.txt")
    parser.add_argument("--rag-top-k", type = int, default = 3)

    args = parser.parse_args()

    system_prompt = Path(args.system_prompt_file).read_text()
    corpus_text = Path(args.corpus_file).read_text()
    rag_top_k = args.rag_top_k
    
    ## Setup data and retrieval system
        # Load input dataset
    # corpus = [ tokenize(chunk.strip()) for chunk in corpus_text.split("\n\n") if chunk.strip()]
    corpus = {}
    for statement in corpus_text.split("\n\n"):
        if statement.strip():
            tokenized_statement = tokenize(statement.strip())
            corpus[hash(statement)] = {
                    "tokenized_statement": tokenized_statement,
                    "original_statement": statement
                }

        # Initialize Retriever with corpus
    retriever = QARetriever(corpus)

    ## Setup LLM loop
        # Setup session to model
    model_endpoint_config = {
        "base_url" : os.getenv("LM_STUDIO_BASE_URL"),
        "model_id" : os.getenv("LM_STUDIO_MODEL"),
    }
    model_client = ModelClient(system_prompt, model_endpoint_config)

    ## model loop
        # while application is running
    while True: 
        # Read question from terminal
        question = input("> ")

        if question.lower() in STOP_SESSION_WORDS:
            break

        # Retrieve context from corpus
        context = retriever.retrieve_top_k(question, rag_top_k)

        print("\nRetrieved context:")
        for item in context:
            print("-", item[:200])
        # send question + context to model_client
        response = model_client.question_answering(question, context)
        # Retrieve response and send to terminal
        print("Thinking...")
        print(f"\nAssistant: {response}\n")


if __name__ == "__main__":
    load_dotenv()
    main()
