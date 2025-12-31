import pandas as pd
import re
from typing import List, Dict, Tuple, Optional

from knowledgeGraph import HSNKnowledgeGraph


class HSNRAGDocumentCreation:
    """Create and manage RAG documents for HSN codes with optimizations"""

    def __init__(self, hsn_df: pd.DataFrame, kg: Optional[HSNKnowledgeGraph] = None):
        self.hsn_df = hsn_df
        self.kg = kg  # Store KG reference for validation

    @staticmethod
    def get_full_hierarchy(kg, hsn_code: str) -> Dict[str, Dict]:
        """Extract complete hierarchy for an HSN code"""
        hsn_node = f"HSN_{hsn_code}" if not hsn_code.startswith("HSN_") else hsn_code

        if hsn_node not in kg.graph:
            raise ValueError(f"HSN code '{hsn_code}' not found in knowledge graph")

        hierarchy = {}
        current = hsn_node

        while True:
            parents = list(kg.graph.predecessors(current))
            if not parents:
                break
            parent = parents[0]
            node_data = kg.graph.nodes[parent]

            # Check if type exists
            if "type" not in node_data:
                raise ValueError(f"Node {parent} missing 'type' attribute. Data: {node_data}")

            hierarchy[node_data["type"]] = node_data
            current = parent

        # Add HSN node
        hsn_data = kg.graph.nodes[hsn_node]
        if "type" not in hsn_data:
            raise ValueError(f"HSN node {hsn_node} missing 'type' attribute")
        hierarchy["HSN"] = hsn_data

        return hierarchy

    def build_rag_document(self, kg, hsn_code: str) -> str:
        """Build formatted RAG document with enhanced context"""
        try:
            hsn_id = f"HSN_{hsn_code}"
            h = self.get_full_hierarchy(kg, hsn_id)

            # Validate all required hierarchy levels exist
            required_levels = ['Chapter', 'Heading', 'Subheading', 'HSN']
            missing_levels = [level for level in required_levels if level not in h]

            if missing_levels:
                print(f"Warning: {hsn_code} missing levels: {missing_levels}")
                return ""

            # Parse policy conditions (handles both chapter and HSN-specific)
            policy_condition = h['HSN'].get('policy_condition', 'None specified')

            # Build more comprehensive document with searchable keywords
            doc = f"""HSN Code: {hsn_code}
Product Description: {h['HSN']['description']}

Classification Hierarchy:
- Chapter {h['Chapter']['code']}: {h['Chapter']['description']}
- Heading {h['Heading']['code']}: {h['Heading']['description']}
- Subheading {h['Subheading']['code']}: {h['Subheading']['description']}
- HSN Code {hsn_code}: {h['HSN']['description']}

Export Policy: {h['HSN'].get('export_policy', 'Not specified')}
Policy Conditions: {policy_condition}

Keywords: {hsn_code}, {h['Chapter']['code']}, {h['Heading']['code']}, {h['Subheading']['code']}, export policy, policy conditions, {h['HSN']['description'].lower()}"""

            return doc.strip()
        except Exception as e:
            print(f"Error building document for {hsn_code}: {e}")
            return ""

    def create_rag_documents(self, kg) -> Tuple[List[str], List[Dict]]:
        """Create RAG documents with enhanced metadata"""
        rag_docs = []
        rag_metadata = []

        for node, data in kg.graph.nodes(data=True):
            if data.get("type") == "HSN":
                code = data["code"]
                doc = self.build_rag_document(kg, code)
                if doc:
                    try:
                        hierarchy = self.get_full_hierarchy(kg, f"HSN_{code}")
                        rag_docs.append(doc)
                        rag_metadata.append({
                            "hsn_code": code,
                            "description": data.get("description", ""),
                            "export_policy": data.get("export_policy", ""),
                            "chapter_code": hierarchy['Chapter']['description'],
                            "heading_code": hierarchy['Heading']['code'],
                            "subheading_code": hierarchy['Subheading']['code']
                        })

                    except Exception as e:
                        print(f"Error getting hierarchy for {code}: {e}")
                        continue

        return rag_docs, rag_metadata

    def save_rag_documents(self, kg, folder_path: str = "./hsn_rag"):
        """Save RAG documents to FAISS vector store"""
        try:
            from langchain_openai import OpenAIEmbeddings
            from langchain_community.vectorstores import FAISS
        except ImportError:
            raise ImportError("Install langchain packages: pip install langchain-openai langchain-community")

        embeddings = OpenAIEmbeddings()
        rag_docs, rag_metadata = self.create_rag_documents(kg)

        if not rag_docs:
            raise ValueError("No RAG documents created")

        vector_store = FAISS.from_texts(
            texts=rag_docs,
            embedding=embeddings,
            metadatas=rag_metadata
        )
        vector_store.save_local(folder_path)
        print(f"✓ Saved {len(rag_docs)} documents to {folder_path}")

    def retrieve_candidates(self, query: str, folder_path: str = "./hsn_rag", k: int = 5):
        """Retrieve and rerank relevant HSN documents"""
        try:
            from langchain_openai import OpenAIEmbeddings
            from langchain_community.vectorstores import FAISS
        except ImportError:
            raise ImportError("Install langchain packages: pip install langchain-openai langchain-community")

        embeddings = OpenAIEmbeddings()
        vector_store = FAISS.load_local(
            folder_path,
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )

        # Retrieve more candidates for reranking
        results = vector_store.similarity_search_with_score(query, k=k*2)

        # Filter and rerank based on relevance score
        filtered_results = [
            (doc, score) for doc, score in results
            if score < 1.5  # Lower score = more similar
        ]

        # Return top k after filtering
        return [doc for doc, score in filtered_results[:k]]




    def answer_query(self, query: str, folder_path: str = "./hsn_rag",
                    model: str = "gpt-4o", return_sources: bool = True):
        """Answer query with improved prompt engineering"""
        # Direct HSN lookup (no RAG)
        hsn_match = re.search(r"\b\d{8}\b", query)
        if hsn_match and self.kg:
            code = hsn_match.group()
            hierarchy = self.get_full_hierarchy(self.kg, f"HSN_{code}")

            return f"""
        HSN Code: {code}
        Chapter {hierarchy['Chapter']['code']}: {hierarchy['Chapter']['description']}
        Heading {hierarchy['Heading']['code']}: {hierarchy['Heading']['description']}
        Subheading {hierarchy['Subheading']['code']}: {hierarchy['Subheading']['description']}
        Description: {hierarchy['HSN']['description']}
        Export Policy: {hierarchy['HSN'].get('export_policy', 'Not specified')}
        """


        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError("Install langchain-openai: pip install langchain-openai")

        # Retrieve candidates
        results = self.retrieve_candidates(query, folder_path)

        if not results:
            return "No relevant HSN codes found for this query."

        # Build context with source tracking
        context_parts = []
        for idx, r in enumerate(results, 1):
            context_parts.append(f"[Source {idx}]\n{r.page_content}")
        context = "\n\n".join(context_parts)

        prompt = f"""You are an HSN code classification expert. Answer the question using ONLY the provided context.

            You MUST strictly follow the decision rules below using ONLY the provided context.

            Context:
            {context}

            User Question:
            {query}
            IMPORTANT:
              - HSN classification is hierarchical.
              - A query may match a Chapter (2-digit), Heading (4-digit), or Subheading (6-digit)
                even if it does not directly match an 8-digit HSN code.
              - If a query matches a Subheading description, it MUST be treated as a valid match
                and evaluated against its child 8-digit HSN codes.
              - Lack of a direct 8-digit match does NOT imply information is unavailable.

            Decision Rules:
            1. If exactly ONE HSN code clearly matches the product description in the context,
              - Provide that HSN code as the final answer.
              - Include full hierarchy details (Chapter, Heading, Subheading).
              - Do NOT ask follow-up questions.

            2. If MULTIPLE HSN codes under the SAME subheading match the description,
              - Do NOT choose one.
              - Present the matching HSN codes as options.
              - Clearly explain the difference between them using their descriptions.
              - Ask the user to clarify which option applies.

            3. If the context matches HSN codes from DIFFERENT subheadings or is too broad,
              - Do NOT provide any HSN code.
              - Ask the user for more specific product details.

            4. If the query matches a Subheading description (6-digit level)
                and that subheading has multiple child HSN codes,
                - Do NOT provide a final HSN code.
                - List the child HSN codes.
                - Ask the user to clarify.


            5. If the user query matches a Chapter, Heading, or Subheading description
                and that level has multiple child HSN codes,
                - Do NOT provide a final HSN code.
                - Ask the user to clarify among the child HSN options.


            Additional Instructions:
            - Use only the provided context.
            - Do not invent or guess HSN codes.
            - Be concise and precise.
            - Cite the relevant source number [Source N] for each fact.

            Answer:
            """

        llm = ChatOpenAI(temperature=0, model=model)
        response = llm.invoke(prompt)

        if return_sources:
            sources = "\n\n".join([
                f"[Source {idx}] HSN: {r.metadata.get('hsn_code', 'N/A')} - {r.metadata.get('description', 'N/A')[:50]}..."
                for idx, r in enumerate(results, 1)
            ])
            return f"{response.content}\n\n---\nRelevant Sources:\n{sources}"

        return response.content
