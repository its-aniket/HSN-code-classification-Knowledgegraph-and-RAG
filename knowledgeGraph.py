import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple
from matplotlib.patches import Patch


class HSNKnowledgeGraph:
    """Build and manage HSN Knowledge Graph with hierarchy visualization"""

    # Node type configurations
    NODE_CONFIG = {
        "Chapter": {"prefix": "CH_", "color": "#FFD700", "relationship": "HAS_HEADING"},
        "Heading": {"prefix": "HD_", "color": "#87CEEB", "relationship": "HAS_SUBHEADING"},
        "Subheading": {"prefix": "SHD_", "color": "#90EE90", "relationship": "HAS_HSN"},
        "HSN": {"prefix": "HSN_", "color": "#FFA07A", "relationship": None}
    }

    def __init__(self):
        self.graph = nx.DiGraph()

    def add_node(self, node_id: str, attributes: Dict[str, Any]):
        """Add node with attributes to graph"""
        self.graph.add_node(node_id, **attributes)

    def add_edge(self, parent: str, child: str, relationship: str):
        """Add directed edge between nodes"""
        self.graph.add_edge(parent, child, relation=relationship)

    def get_subcodes(self, node_id: str) -> List[str]:
        """Get all child nodes"""
        return list(self.graph.successors(node_id))

    def get_parent_codes(self, node_id: str) -> List[str]:
        """Get all parent nodes"""
        return list(self.graph.predecessors(node_id))

    def get_hierarchy(self, hsn_code: str) -> Dict[str, Dict]:
        """Get complete hierarchy from HSN to Chapter"""
        hierarchy = {}
        current = self._normalize_node_id(hsn_code, "HSN")

        if current not in self.graph:
            raise ValueError(f"Node '{hsn_code}' not found in graph")

        # Traverse up the hierarchy
        while current in self.graph:
            node_data = self.graph.nodes[current]
            node_type = node_data.get("type", "Unknown")
            hierarchy[node_type] = node_data

            parents = list(self.graph.predecessors(current))
            if not parents:
                break
            current = parents[0]

        return hierarchy

    def load_data(self, chapter_csv, heading_csv,
                  subheading_csv, hsn_csv):
        """Load all HSN data from CSV files"""
        print("Loading data into knowledge graph...")

        # Build graph structure
        self._build_chapter_nodes(chapter_csv)
        self._build_hierarchy_nodes(heading_csv, "Heading", "chapter_code")
        self._build_hierarchy_nodes(subheading_csv, "Subheading", "heading_code")
        self._build_hsn_nodes(hsn_csv)

        print(f"✓ Graph built: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges")

    def _build_chapter_nodes(self, df: pd.DataFrame):
        """Build chapter-level nodes"""
        for _, row in df.iterrows():
            node_id = f"{self.NODE_CONFIG['Chapter']['prefix']}{row.chapter_code}"
            self.add_node(node_id, {
                "type": "Chapter",
                "code": row.chapter_code,
                "description": row.chapter_description
            })

    def _build_hierarchy_nodes(self, df: pd.DataFrame, node_type: str,
                               parent_col: str):
        """Generic method to build heading/subheading nodes"""
        config = self.NODE_CONFIG[node_type]
        parent_type = "Chapter" if node_type == "Heading" else "Heading"
        parent_config = self.NODE_CONFIG[parent_type]

        code_col = f"{node_type.lower()}_code"
        desc_col = f"{node_type.lower()}_description"

        for _, row in df.iterrows():
            # Create node
            node_id = f"{config['prefix']}{row[code_col]}"
            self.add_node(node_id, {
                "type": node_type,
                "code": row[code_col],
                "description": row[desc_col]
            })

            # Create edge to parent
            parent_id = f"{parent_config['prefix']}{row[parent_col]}"
            self.add_edge(parent_id, node_id, parent_config['relationship'])

    def _build_hsn_nodes(self, df: pd.DataFrame):
        """Build HSN-level nodes (leaf nodes)"""
        for _, row in df.iterrows():
            hsn_id = f"{self.NODE_CONFIG['HSN']['prefix']}{row.hsn_code}"
            self.add_node(hsn_id, {
                "type": "HSN",
                "code": row.hsn_code,
                "description": row.code_description,
                "export_policy": row.export_policy,
            })

            # Link to subheading
            parent_id = f"{self.NODE_CONFIG['Subheading']['prefix']}{row.subheading_code}"
            self.add_edge(parent_id, hsn_id,
                         self.NODE_CONFIG['Subheading']['relationship'])

    def _normalize_node_id(self, code: str, node_type: str) -> str:
        """Normalize node ID with proper prefix"""
        prefix = self.NODE_CONFIG[node_type]["prefix"]
        return code if code.startswith(prefix) else f"{prefix}{code}"

    def _collect_hierarchy_nodes(self, node_id: str,
                                 include_siblings: bool) -> Tuple[set, list]:
        """Collect nodes and edges for hierarchy visualization"""
        nodes = set([node_id])
        edges = []

        # Walk up to root
        current = node_id
        while True:
            parents = list(self.graph.predecessors(current))
            if not parents:
                break
            parent = parents[0]
            nodes.add(parent)
            edges.append((parent, current))
            current = parent

        # Add siblings if requested
        if include_siblings:
            parent = list(self.graph.predecessors(node_id))
            if parent:
                siblings = list(self.graph.successors(parent[0]))
                for sib in siblings:
                    if sib != node_id:
                        nodes.add(sib)
                        edges.append((parent[0], sib))

        return nodes, edges
