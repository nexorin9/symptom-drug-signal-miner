"""Drug-Symptom Knowledge Graph construction using NetworkX.

This module builds a knowledge graph of drug-symptom ADR signals,
supporting department-level layering for structured analysis.
"""

import json
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx

from ..data.models import ADRSignal, DepartmentSignalSummary, SignalStrength


@dataclass
class GraphNode:
    """Represents a node in the knowledge graph."""

    node_id: str
    node_type: str  # "drug", "symptom", "department"
    label: str
    department: Optional[str] = None
    # For drug/symptom nodes
    signal_count: int = 0
    strong_signal_count: int = 0
    # For department nodes
    total_signals: int = 0
    strong_signals: int = 0


@dataclass
class GraphEdge:
    """Represents an edge in the knowledge graph."""

    source: str
    target: str
    weight: float = 0.0  # Signal strength or count
    signal_count: int = 0
    prr: Optional[float] = None
    ic: Optional[float] = None
    signal_strength: SignalStrength = SignalStrength.NONE


class DrugSymptomGraph:
    """Knowledge graph for drug-symptom ADR signals.

    Nodes:
        - Drug nodes: individual drugs involved in signals
        - Symptom nodes: symptoms that appear with drugs
        - Department nodes: departments where signals were detected

    Edges:
        - Drug-Symptom: weighted by signal strength/count
        - Department-Drug: grouping relationship
        - Department-Symptom: grouping relationship
    """

    NODE_TYPE_DRUG = "drug"
    NODE_TYPE_SYMPTOM = "symptom"
    NODE_TYPE_DEPARTMENT = "department"

    def __init__(self):
        """Initialize an empty drug-symptom knowledge graph."""
        self.graph = nx.MultiDiGraph()
        self._drug_nodes: set[str] = set()
        self._symptom_nodes: set[str] = set()
        self._department_nodes: set[str] = set()
        self._node_data: dict[str, GraphNode] = {}

    def add_drug_node(
        self,
        drug_name: str,
        department: Optional[str] = None,
        signal_count: int = 0,
        strong_signal_count: int = 0,
    ) -> None:
        """Add a drug node to the graph.

        Args:
            drug_name: Name of the drug.
            department: Department where the drug is used.
            signal_count: Total number of signals involving this drug.
            strong_signal_count: Number of strong signals involving this drug.
        """
        if drug_name in self._drug_nodes:
            # Update existing node
            node_data = self._node_data[drug_name]
            node_data.signal_count += signal_count
            node_data.strong_signal_count += strong_signal_count
            return

        self._drug_nodes.add(drug_name)
        node_id = f"drug:{drug_name}"
        self._node_data[drug_name] = GraphNode(
            node_id=node_id,
            node_type=self.NODE_TYPE_DRUG,
            label=drug_name,
            department=department,
            signal_count=signal_count,
            strong_signal_count=strong_signal_count,
        )
        self.graph.add_node(node_id, **{
            "node_type": self.NODE_TYPE_DRUG,
            "label": drug_name,
            "department": department,
        })

    def add_symptom_node(
        self,
        symptom_name: str,
        signal_count: int = 0,
        strong_signal_count: int = 0,
    ) -> None:
        """Add a symptom node to the graph.

        Args:
            symptom_name: Name of the symptom.
            signal_count: Total number of signals involving this symptom.
            strong_signal_count: Number of strong signals involving this symptom.
        """
        if symptom_name in self._symptom_nodes:
            # Update existing node
            node_data = self._node_data[symptom_name]
            node_data.signal_count += signal_count
            node_data.strong_signal_count += strong_signal_count
            return

        self._symptom_nodes.add(symptom_name)
        node_id = f"symptom:{symptom_name}"
        self._node_data[symptom_name] = GraphNode(
            node_id=node_id,
            node_type=self.NODE_TYPE_SYMPTOM,
            label=symptom_name,
            signal_count=signal_count,
            strong_signal_count=strong_signal_count,
        )
        self.graph.add_node(node_id, **{
            "node_type": self.NODE_TYPE_SYMPTOM,
            "label": symptom_name,
        })

    def add_department_node(
        self,
        department: str,
        total_signals: int = 0,
        strong_signals: int = 0,
    ) -> None:
        """Add a department node to the graph.

        Args:
            department: Name of the department.
            total_signals: Total signals in this department.
            strong_signals: Number of strong signals in this department.
        """
        if department in self._department_nodes:
            # Update existing node
            node_data = self._node_data[department]
            node_data.total_signals += total_signals
            node_data.strong_signals += strong_signals
            return

        self._department_nodes.add(department)
        node_id = f"dept:{department}"
        self._node_data[department] = GraphNode(
            node_id=node_id,
            node_type=self.NODE_TYPE_DEPARTMENT,
            label=department,
            total_signals=total_signals,
            strong_signals=strong_signals,
        )
        self.graph.add_node(node_id, **{
            "node_type": self.NODE_TYPE_DEPARTMENT,
            "label": department,
        })

    def add_drug_symptom_edge(
        self,
        drug_name: str,
        symptom_name: str,
        signal: ADRSignal,
        weight: Optional[float] = None,
    ) -> None:
        """Add an edge between a drug and symptom node.

        Args:
            drug_name: Name of the drug.
            symptom_name: Name of the symptom.
            signal: ADRSignal containing signal metrics.
            weight: Edge weight (defaults to signal count).
        """
        # Ensure nodes exist
        if drug_name not in self._drug_nodes:
            self.add_drug_node(drug_name, signal.department)
        if symptom_name not in self._symptom_nodes:
            self.add_symptom_node(symptom_name)

        # Update node signal counts
        if drug_name in self._node_data:
            self._node_data[drug_name].signal_count += 1
            if signal.is_strong_signal():
                self._node_data[drug_name].strong_signal_count += 1
        if symptom_name in self._node_data:
            self._node_data[symptom_name].signal_count += 1
            if signal.is_strong_signal():
                self._node_data[symptom_name].strong_signal_count += 1

        # Use PRR as weight if not provided
        edge_weight = weight if weight is not None else (signal.prr or signal.a or 1)

        drug_node_id = f"drug:{drug_name}"
        symptom_node_id = f"symptom:{symptom_name}"

        # Check if edge already exists and update
        edge_exists = self.graph.has_edge(drug_node_id, symptom_node_id)
        if edge_exists:
            # Update existing edge weight (take max)
            existing_weight = self.graph[drug_node_id][symptom_node_id][0].get("weight", 0)
            self.graph[drug_node_id][symptom_node_id][0]["weight"] = max(existing_weight, edge_weight)
            self.graph[drug_node_id][symptom_node_id][0]["signal_count"] += 1
        else:
            self.graph.add_edge(
                drug_node_id,
                symptom_node_id,
                weight=edge_weight,
                signal_count=1,
                prr=signal.prr,
                ic=signal.ic,
                signal_strength=signal.signal_strength.value,
                temporal_windows={
                    "short": signal.short_window_count,
                    "delayed": signal.delayed_window_count,
                    "long": signal.long_window_count,
                },
            )

    def add_department_grouping(self, department: str, drugs: list[str], symptoms: list[str]) -> None:
        """Add department grouping edges.

        Creates edges from department node to all its drugs and symptoms.

        Args:
            department: Department name.
            drugs: List of drug names in this department.
            symptoms: List of symptom names in this department.
        """
        if department not in self._department_nodes:
            self.add_department_node(department)

        dept_node_id = f"dept:{department}"

        for drug in drugs:
            drug_node_id = f"drug:{drug}"
            if self.graph.has_node(drug_node_id):
                if not self.graph.has_edge(dept_node_id, drug_node_id):
                    self.graph.add_edge(dept_node_id, drug_node_id, edge_type="dept_drug")

        for symptom in symptoms:
            symptom_node_id = f"symptom:{symptom}"
            if self.graph.has_node(symptom_node_id):
                if not self.graph.has_edge(dept_node_id, symptom_node_id):
                    self.graph.add_edge(dept_node_id, symptom_node_id, edge_type="dept_symptom")

    def build_from_signals(
        self,
        signals: list[ADRSignal],
        department_summaries: Optional[dict[str, DepartmentSignalSummary]] = None,
    ) -> None:
        """Build the knowledge graph from a list of ADR signals.

        Args:
            signals: List of ADRSignal objects.
            department_summaries: Optional dict of department summaries for grouping.
        """
        # Add all drug and symptom nodes
        for signal in signals:
            self.add_drug_node(
                signal.drug_name,
                department=signal.department,
                signal_count=1,
                strong_signal_count=1 if signal.is_strong_signal() else 0,
            )
            self.add_symptom_node(
                signal.symptom_name,
                signal_count=1,
                strong_signal_count=1 if signal.is_strong_signal() else 0,
            )

        # Add edges for each signal
        for signal in signals:
            self.add_drug_symptom_edge(
                signal.drug_name,
                signal.symptom_name,
                signal,
            )

        # Add department grouping
        if department_summaries:
            for dept_name, summary in department_summaries.items():
                self.add_department_node(
                    dept_name,
                    total_signals=summary.total_signals,
                    strong_signals=summary.strong_signals,
                )
                # Collect drugs and symptoms for this department from signals
                drugs = set()
                symptoms = set()
                for signal in signals:
                    if signal.department == dept_name:
                        drugs.add(signal.drug_name)
                        symptoms.add(signal.symptom_name)
                self.add_department_grouping(dept_name, list(drugs), list(symptoms))

    def get_department_subgraph(self, department: str) -> nx.MultiDiGraph:
        """Get a subgraph containing only nodes and edges for a specific department.

        Args:
            department: Department name.

        Returns:
            Subgraph containing only the department's drug-symptom relationships.
        """
        dept_node_id = f"dept:{department}"

        if not self.graph.has_node(dept_node_id):
            # Return empty graph if department not found
            return nx.MultiDiGraph()

        # Get all drug and symptom nodes connected to this department
        subgraph_nodes = {dept_node_id}
        for neighbor in self.graph.neighbors(dept_node_id):
            subgraph_nodes.add(neighbor)
        for predecessor in self.graph.predecessors(dept_node_id):
            subgraph_nodes.add(predecessor)

        return self.graph.subgraph(subgraph_nodes).copy()

    def get_drug_neighbors(self, drug_name: str) -> list[tuple[str, dict]]:
        """Get all symptom neighbors of a drug.

        Args:
            drug_name: Name of the drug.

        Returns:
            List of (symptom_name, edge_attributes) tuples.
        """
        drug_node_id = f"drug:{drug_name}"
        if not self.graph.has_node(drug_node_id):
            return []

        neighbors = []
        for neighbor in self.graph.neighbors(drug_node_id):
            if neighbor.startswith("symptom:"):
                symptom_name = neighbor.replace("symptom:", "")
                edge_data = self.graph[drug_node_id][neighbor][0]
                neighbors.append((symptom_name, edge_data))
        return neighbors

    def get_symptom_neighbors(self, symptom_name: str) -> list[tuple[str, dict]]:
        """Get all drug neighbors of a symptom.

        Args:
            symptom_name: Name of the symptom.

        Returns:
            List of (drug_name, edge_attributes) tuples.
        """
        symptom_node_id = f"symptom:{symptom_name}"
        if not self.graph.has_node(symptom_node_id):
            return []

        neighbors = []
        for neighbor in self.graph.neighbors(symptom_node_id):
            if neighbor.startswith("drug:"):
                drug_name = neighbor.replace("drug:", "")
                edge_data = self.graph[symptom_node_id][neighbor][0]
                neighbors.append((drug_name, edge_data))
        return neighbors

    def get_graph_stats(self) -> dict:
        """Get statistics about the knowledge graph.

        Returns:
            Dict with graph statistics.
        """
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "drug_nodes": len(self._drug_nodes),
            "symptom_nodes": len(self._symptom_nodes),
            "department_nodes": len(self._department_nodes),
            "total_edges": self.graph.number_of_edges(),
            "drug_symptom_edges": sum(
                1 for u, v in self.graph.edges()
                if u.startswith("drug:") and v.startswith("symptom:")
            ),
        }

    def export_to_dict(self) -> dict:
        """Export the graph to a dictionary format.

        Returns:
            Dict containing nodes and edges with all attributes.
        """
        nodes = []
        for node_id in self.graph.nodes():
            node_data = self.graph.nodes[node_id]
            nodes.append({
                "id": node_id,
                "type": node_data.get("node_type"),
                "label": node_data.get("label"),
                "department": node_data.get("department"),
            })

        edges = []
        for u, v, data in self.graph.edges(data=True):
            edges.append({
                "source": u,
                "target": v,
                "weight": data.get("weight", 0),
                "signal_count": data.get("signal_count", 0),
                "prr": data.get("prr"),
                "ic": data.get("ic"),
                "signal_strength": data.get("signal_strength"),
            })

        return {
            "nodes": nodes,
            "edges": edges,
            "stats": self.get_graph_stats(),
        }

    def export_to_json(self, filepath: Optional[str] = None) -> str:
        """Export the graph to JSON format.

        Args:
            filepath: Optional file path to save JSON. If None, returns string.

        Returns:
            JSON string of the graph.
        """
        data = self.export_to_dict()
        json_str = json.dumps(data, ensure_ascii=False, indent=2)

        if filepath:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(json_str)

        return json_str

    def get_strong_signal_subgraph(self, min_strength: SignalStrength = SignalStrength.MODERATE) -> nx.MultiDiGraph:
        """Get a subgraph containing only edges above a certain signal strength.

        Args:
            min_strength: Minimum signal strength to include.

        Returns:
            Filtered subgraph containing only significant edges.
        """
        strength_order = {
            SignalStrength.NONE: 0,
            SignalStrength.WEAK: 1,
            SignalStrength.MODERATE: 2,
            SignalStrength.STRONG: 3,
        }
        min_level = strength_order.get(min_strength, 0)

        filtered_graph = nx.MultiDiGraph()
        for u, v, data in self.graph.edges(data=True):
            edge_strength = SignalStrength(data.get("signal_strength", "none"))
            edge_level = strength_order.get(edge_strength, 0)
            if edge_level >= min_level:
                filtered_graph.add_edge(u, v, **data)

        # Add only nodes that have edges in filtered graph
        for node in filtered_graph.nodes():
            filtered_graph.nodes[node].update(self.graph.nodes[node])

        return filtered_graph

    def get_centrality_scores(self) -> dict[str, dict[str, float]]:
        """Calculate centrality scores for nodes in the graph.

        Returns:
            Dict with different centrality measures.
        """
        # Convert to undirected for some centrality measures
        undirected = self.graph.to_undirected()

        # Degree centrality for drug-symptom edges
        degree_centrality = nx.degree_centrality(undirected)

        # Betweenness centrality
        betweenness = nx.betweenness_centrality(undirected)

        # For directed graph - in-degree for symptoms (how many drugs point to them)
        in_degree = dict(self.graph.in_degree())
        out_degree = dict(self.graph.out_degree())

        return {
            "degree_centrality": degree_centrality,
            "betweenness_centrality": betweenness,
            "in_degree": in_degree,
            "out_degree": out_degree,
        }


def main():
    """CLI entry point for knowledge graph testing."""
    import argparse

    parser = argparse.ArgumentParser(
        description="药物-症状知识图谱构建",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--signals",
        required=True,
        help="ADR信号JSON文件路径",
    )
    parser.add_argument(
        "--output",
        help="输出JSON文件路径",
    )
    parser.add_argument(
        "--department",
        help="仅导出特定科室的子图",
    )

    args = parser.parse_args()

    # Load signals
    with open(args.signals, "r", encoding="utf-8") as f:
        import json
        signals_data = json.load(f)

    # Parse signals into ADRSignal objects
    from ..data.models import ADRSignal, SignalStrength

    signals = []
    for item in signals_data:
        signal = ADRSignal(
            drug_name=item.get("drug_name", ""),
            symptom_name=item.get("symptom_name", ""),
            department=item.get("department"),
            prr=item.get("prr"),
            prr_chi2=item.get("prr_chi2"),
            ic=item.get("ic"),
            ic_e_value=item.get("ic_e_value"),
            a=item.get("a", 0),
            b=item.get("b", 0),
            c=item.get("c", 0),
            d=item.get("d", 0),
            signal_strength=SignalStrength(item.get("signal_strength", "none")),
            prr_signal=SignalStrength(item.get("prr_signal", "none")),
            bcppn_signal=SignalStrength(item.get("bcppn_signal", "none")),
            short_window_count=item.get("short_window_count", 0),
            delayed_window_count=item.get("delayed_window_count", 0),
            long_window_count=item.get("long_window_count", 0),
            total_patients=item.get("total_patients", 0),
        )
        signals.append(signal)

    # Build graph
    graph_builder = DrugSymptomGraph()
    graph_builder.build_from_signals(signals)

    # Output
    if args.department:
        subgraph = graph_builder.get_department_subgraph(args.department)
        # Export department subgraph
        nodes = []
        for node_id in subgraph.nodes():
            node_data = subgraph.nodes[node_id]
            nodes.append({
                "id": node_id,
                "type": node_data.get("node_type"),
                "label": node_data.get("label"),
            })
        edges = []
        for u, v, data in subgraph.edges(data=True):
            edges.append({
                "source": u,
                "target": v,
                "weight": data.get("weight", 0),
            })
        output_data = {"nodes": nodes, "edges": edges}
        json_str = json.dumps(output_data, ensure_ascii=False, indent=2)
    else:
        json_str = graph_builder.export_to_json()

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(json_str)
        print(f"知识图谱已保存到: {args.output}")
        print(f"统计: {graph_builder.get_graph_stats()}")
    else:
        print(json_str)


if __name__ == "__main__":
    main()
