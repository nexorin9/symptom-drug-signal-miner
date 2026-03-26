"""Knowledge graph visualization using matplotlib.

This module generates visual representations of the drug-symptom
knowledge graph with department-based coloring and signal strength mapping.
"""

import argparse
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np

from .knowledge_graph import DrugSymptomGraph
from ..data.models import SignalStrength


# Department color palette - distinct colors for up to 12 departments
DEPARTMENT_COLORS = [
    "#E74C3C",  # Red
    "#3498DB",  # Blue
    "#2ECC71",  # Green
    "#9B59B6",  # Purple
    "#F39C12",  # Orange
    "#1ABC9C",  # Teal
    "#E91E63",  # Pink
    "#795548",  # Brown
    "#607D8B",  # Blue Grey
    "#FF5722",  # Deep Orange
    "#673AB7",  # Deep Purple
    "#00BCD4",  # Cyan
]

# Signal strength colors
SIGNAL_STRENGTH_COLORS = {
    SignalStrength.STRONG: "#E74C3C",    # Red - strong signal
    SignalStrength.MODERATE: "#F39C12",   # Orange - moderate
    SignalStrength.WEAK: "#3498DB",       # Blue - weak
    SignalStrength.NONE: "#BDC3C7",       # Grey - no signal
}

# Node type shapes
NODE_TYPE_SIZES = {
    "drug": 800,
    "symptom": 600,
    "department": 1200,
}

# Edge width range
MIN_EDGE_WIDTH = 0.5
MAX_EDGE_WIDTH = 5.0


class GraphVisualizer:
    """Visualizer for drug-symptom knowledge graphs.

    Generates matplotlib figures showing:
    - Drug nodes (circles)
    - Symptom nodes (diamonds)
    - Department nodes (squares)
    - Edges weighted by signal strength
    """

    def __init__(self, graph: DrugSymptomGraph, figsize: tuple[int, int] = (16, 12)):
        """Initialize the visualizer.

        Args:
            graph: DrugSymptomGraph instance to visualize.
            figsize: Figure size in inches (width, height).
        """
        self.graph = graph
        self.figsize = figsize
        self._dept_colors: dict[str, str] = {}
        self._next_color_idx = 0

    def _get_dept_color(self, department: Optional[str]) -> str:
        """Get or assign a color for a department.

        Args:
            department: Department name.

        Returns:
            Hex color string for the department.
        """
        if department is None:
            return "#95A5A6"  # Grey for no department

        if department not in self._dept_colors:
            self._dept_colors[department] = DEPARTMENT_COLORS[
                self._next_color_idx % len(DEPARTMENT_COLORS)
            ]
            self._next_color_idx += 1

        return self._dept_colors[department]

    def _get_signal_color(self, signal_strength: SignalStrength) -> str:
        """Get color for a signal strength level."""
        return SIGNAL_STRENGTH_COLORS.get(signal_strength, SIGNAL_STRENGTH_COLORS[SignalStrength.NONE])

    def _get_signal_width(self, weight: float, max_weight: float) -> float:
        """Map edge weight to line width.

        Args:
            weight: Edge weight value.
            max_weight: Maximum weight in the graph for normalization.

        Returns:
            Line width value.
        """
        if max_weight <= 0:
            return MIN_EDGE_WIDTH
        normalized = min(weight / max_weight, 1.0)
        return MIN_EDGE_WIDTH + normalized * (MAX_EDGE_WIDTH - MIN_EDGE_WIDTH)

    def visualize(
        self,
        title: Optional[str] = None,
        show_labels: bool = True,
        show_legend: bool = True,
        layout: str = "spring",
        max_edge_weight: Optional[float] = None,
    ) -> plt.Figure:
        """Generate a visualization of the knowledge graph.

        Args:
            title: Optional figure title.
            show_labels: Whether to show node labels.
            show_legend: Whether to show the legend.
            layout: Layout algorithm ('spring', 'kamada_kawai', 'circular').
            max_edge_weight: Maximum weight for edge width normalization.

        Returns:
            Matplotlib Figure object.
        """
        fig, ax = plt.subplots(1, 1, figsize=self.figsize)

        if not self.graph.graph.nodes():
            ax.text(0.5, 0.5, "图谱为空，无可显示节点", ha="center", va="center", fontsize=14)
            ax.axis("off")
            return fig

        # Get all edge weights for normalization
        if max_edge_weight is None:
            all_weights = [
                data.get("weight", 1)
                for _, _, data in self.graph.graph.edges(data=True)
            ]
            max_weight = max(all_weights) if all_weights else 1.0
        else:
            max_weight = max_edge_weight

        # Separate nodes by type
        drug_nodes = [n for n in self.graph.graph.nodes() if n.startswith("drug:")]
        symptom_nodes = [n for n in self.graph.graph.nodes() if n.startswith("symptom:")]
        dept_nodes = [n for n in self.graph.graph.nodes() if n.startswith("dept:")]

        # Apply layout
        if layout == "spring":
            pos = nx.spring_layout(self.graph.graph.to_undirected(), k=2, iterations=50, seed=42)
        elif layout == "kamada_kawai":
            pos = nx.kamada_kawai_layout(self.graph.graph.to_undirected())
        elif layout == "circular":
            pos = nx.circular_layout(self.graph.graph.to_undirected())
        else:
            pos = nx.spring_layout(self.graph.graph.to_undirected(), k=2, iterations=50, seed=42)

        # Draw department nodes (as squares, behind other nodes)
        dept_color_list = []
        dept_pos = {}
        dept_size = NODE_TYPE_SIZES["department"]
        for node in dept_nodes:
            node_data = self.graph.graph.nodes[node]
            dept = node_data.get("department") or node_data.get("label", "")
            dept_color_list.append(self._get_dept_color(dept))
            dept_pos[node] = pos[node]

        if dept_pos:
            nx.draw_networkx_nodes(
                self.graph.graph, dept_pos,
                nodelist=list(dept_pos.keys()),
                node_color=dept_color_list,
                node_shape="s",
                node_size=dept_size,
                alpha=0.3,
                ax=ax,
            )

        # Draw drug nodes (circles)
        drug_pos = {n: pos[n] for n in drug_nodes if n in pos}
        drug_colors = []
        drug_sizes = []
        for node in drug_nodes:
            node_data = self.graph.graph.nodes[node]
            dept = node_data.get("department")
            drug_colors.append(self._get_dept_color(dept))
            # Size based on signal count (stored in node data)
            signal_count = node_data.get("signal_count", 1)
            drug_sizes.append(NODE_TYPE_SIZES["drug"] * (0.5 + 0.5 * min(signal_count / 5, 1)))

        if drug_pos:
            nx.draw_networkx_nodes(
                self.graph.graph, drug_pos,
                nodelist=list(drug_pos.keys()),
                node_color=drug_colors,
                node_shape="o",
                node_size=drug_sizes,
                alpha=0.9,
                edgecolors="white",
                linewidths=1.5,
                ax=ax,
            )

        # Draw symptom nodes (diamonds)
        symptom_pos = {n: pos[n] for n in symptom_nodes if n in pos}
        symptom_colors = []
        symptom_sizes = []
        for node in symptom_nodes:
            node_data = self.graph.graph.nodes[node]
            # Symptoms don't have departments, use grey
            symptom_colors.append("#95A5A6")
            signal_count = node_data.get("signal_count", 1)
            symptom_sizes.append(NODE_TYPE_SIZES["symptom"] * (0.5 + 0.5 * min(signal_count / 5, 1)))

        if symptom_pos:
            nx.draw_networkx_nodes(
                self.graph.graph, symptom_pos,
                nodelist=list(symptom_pos.keys()),
                node_color=symptom_colors,
                node_shape="D",
                node_size=symptom_sizes,
                alpha=0.9,
                edgecolors="white",
                linewidths=1.5,
                ax=ax,
            )

        # Draw edges with signal strength coloring
        drug_symptom_edges = [
            (u, v, data) for u, v, data in self.graph.graph.edges(data=True)
            if u.startswith("drug:") and v.startswith("symptom:")
        ]

        if drug_symptom_edges:
            # Group edges by signal strength for layered drawing
            for strength in [SignalStrength.STRONG, SignalStrength.MODERATE,
                            SignalStrength.WEAK, SignalStrength.NONE]:
                edges_subset = [
                    (u, v) for u, v, data in drug_symptom_edges
                    if SignalStrength(data.get("signal_strength", "none")) == strength
                ]
                if not edges_subset:
                    continue

                edge_weights = [
                    self._get_signal_width(
                        self.graph.graph[u][v][0].get("weight", 1),
                        max_weight
                    )
                    for u, v in edges_subset
                ]

                nx.draw_networkx_edges(
                    self.graph.graph, pos,
                    edgelist=edges_subset,
                    width=edge_weights,
                    edge_color=[self._get_signal_color(strength)] * len(edges_subset),
                    alpha=0.6,
                    arrows=True if layout == "spring" else False,
                    arrowsize=10 if layout == "spring" else 0,
                    ax=ax,
                )

        # Draw labels
        if show_labels:
            # Drug labels
            drug_labels = {n: n.replace("drug:", "") for n in drug_nodes if n in pos}
            nx.draw_networkx_labels(
                self.graph.graph, drug_pos,
                labels=drug_labels,
                font_size=8,
                font_weight="bold",
                ax=ax,
            )
            # Symptom labels
            symptom_labels = {n: n.replace("symptom:", "") for n in symptom_nodes if n in pos}
            nx.draw_networkx_labels(
                self.graph.graph, symptom_pos,
                labels=symptom_labels,
                font_size=7,
                ax=ax,
            )

        # Draw legend
        if show_legend:
            self._draw_legend(ax)

        # Set title
        if title:
            ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
        else:
            ax.set_title("药物-症状不良反应信号知识图谱", fontsize=14, fontweight="bold", pad=20)

        ax.axis("off")
        plt.tight_layout()

        return fig

    def _draw_legend(self, ax) -> None:
        """Draw a legend for the visualization."""
        # Node type legend
        node_legend_items = [
            mpatches.Patch(color="#3498DB", label="药品节点"),
            mpatches.Patch(color="#95A5A6", label="症状节点"),
            mpatches.Patch(color="#607D8B", alpha=0.3, label="科室节点"),
        ]

        # Signal strength legend
        strength_legend_items = [
            mpatches.Patch(color=self._get_signal_color(SignalStrength.STRONG), label="强信号"),
            mpatches.Patch(color=self._get_signal_color(SignalStrength.MODERATE), label="中信号"),
            mpatches.Patch(color=self._get_signal_color(SignalStrength.WEAK), label="弱信号"),
        ]

        # Department legend (show up to 6)
        dept_legend_items = []
        for i, (dept, color) in enumerate(self._dept_colors.items()):
            if i >= 6:
                dept_legend_items.append(
                    mpatches.Patch(color="black", label=f"... 共 {len(self._dept_colors)} 个科室")
                )
                break
            dept_legend_items.append(mpatches.Patch(color=color, label=dept))

        # Create two legends side by side
        legend1 = ax.legend(
            handles=node_legend_items + strength_legend_items,
            loc="upper left",
            framealpha=0.9,
            fontsize=8,
            title="节点/信号类型",
            title_fontsize=9,
        )
        ax.add_artist(legend1)

        if dept_legend_items:
            ax.legend(
                handles=dept_legend_items,
                loc="upper right",
                framealpha=0.9,
                fontsize=8,
                title="科室分布",
                title_fontsize=9,
            )

    def visualize_department_subgraph(
        self,
        department: str,
        title: Optional[str] = None,
        show_labels: bool = True,
    ) -> plt.Figure:
        """Visualize a specific department's subgraph.

        Args:
            department: Department name.
            title: Optional figure title.
            show_labels: Whether to show node labels.

        Returns:
            Matplotlib Figure object.
        """
        subgraph = self.graph.get_department_subgraph(department)

        if not subgraph.nodes():
            fig, ax = plt.subplots(1, 1, figsize=self.figsize)
            ax.text(0.5, 0.5, f"科室「{department}」无相关图谱数据", ha="center", va="center", fontsize=12)
            ax.axis("off")
            return fig

        # Create a temporary DrugSymptomGraph for visualization
        temp_graph = DrugSymptomGraph()
        temp_graph.graph = subgraph

        # Copy node data
        for node in subgraph.nodes():
            node_data = subgraph.nodes[node]
            if node.startswith("drug:"):
                drug_name = node.replace("drug:", "")
                temp_graph.add_drug_node(
                    drug_name,
                    department=node_data.get("department"),
                    signal_count=node_data.get("signal_count", 1),
                )
            elif node.startswith("symptom:"):
                symptom_name = node.replace("symptom:", "")
                temp_graph.add_symptom_node(
                    symptom_name,
                    signal_count=node_data.get("signal_count", 1),
                )
            elif node.startswith("dept:"):
                dept_name = node.replace("dept:", "")
                temp_graph.add_department_node(dept_name)

        # Visualize with department-specific color
        dept_color = self._get_dept_color(department)

        fig, ax = plt.subplots(1, 1, figsize=(12, 10))

        # Get positions using spring layout
        pos = nx.spring_layout(subgraph.to_undirected(), k=3, iterations=50, seed=42)

        # Separate nodes
        drug_nodes = [n for n in subgraph.nodes() if n.startswith("drug:")]
        symptom_nodes = [n for n in subgraph.nodes() if n.startswith("symptom:")]
        dept_nodes = [n for n in subgraph.nodes() if n.startswith("dept:")]

        # Draw department node
        if dept_nodes:
            nx.draw_networkx_nodes(
                subgraph, pos,
                nodelist=dept_nodes,
                node_color=[dept_color],
                node_shape="s",
                node_size=NODE_TYPE_SIZES["department"],
                alpha=0.3,
                ax=ax,
            )

        # Draw drug nodes
        drug_pos = {n: pos[n] for n in drug_nodes if n in pos}
        drug_colors = [dept_color] * len(drug_nodes)
        nx.draw_networkx_nodes(
            subgraph, drug_pos,
            nodelist=list(drug_pos.keys()),
            node_color=drug_colors,
            node_shape="o",
            node_size=NODE_TYPE_SIZES["drug"],
            alpha=0.9,
            edgecolors="white",
            linewidths=2,
            ax=ax,
        )

        # Draw symptom nodes
        symptom_pos = {n: pos[n] for n in symptom_nodes if n in pos}
        nx.draw_networkx_nodes(
            subgraph, symptom_pos,
            nodelist=list(symptom_pos.keys()),
            node_color=["#95A5A6"],
            node_shape="D",
            node_size=NODE_TYPE_SIZES["symptom"],
            alpha=0.9,
            edgecolors="white",
            linewidths=2,
            ax=ax,
        )

        # Get max weight for normalization
        all_weights = [data.get("weight", 1) for _, _, data in subgraph.edges(data=True)]
        max_weight = max(all_weights) if all_weights else 1.0

        # Draw edges
        drug_symptom_edges = [
            (u, v) for u, v in subgraph.edges() if u.startswith("drug:") and v.startswith("symptom:")
        ]
        for u, v in drug_symptom_edges:
            data = subgraph[u][v][0]
            weight = self._get_signal_width(data.get("weight", 1), max_weight)
            strength = SignalStrength(data.get("signal_strength", "none"))
            nx.draw_networkx_edges(
                subgraph, pos,
                edgelist=[(u, v)],
                width=weight,
                edge_color=[self._get_signal_color(strength)],
                alpha=0.7,
                arrows=True,
                arrowsize=15,
                ax=ax,
            )

        # Draw labels
        if show_labels:
            drug_labels = {n: n.replace("drug:", "") for n in drug_nodes if n in pos}
            nx.draw_networkx_labels(
                subgraph, drug_pos,
                labels=drug_labels,
                font_size=9,
                font_weight="bold",
                ax=ax,
            )
            symptom_labels = {n: n.replace("symptom:", "") for n in symptom_nodes if n in pos}
            nx.draw_networkx_labels(
                subgraph, symptom_pos,
                labels=symptom_labels,
                font_size=8,
                ax=ax,
            )

        # Title
        dept_title = title or f"科室「{department}」药物-症状信号图谱"
        ax.set_title(dept_title, fontsize=13, fontweight="bold", pad=15)

        # Legend for signal strength
        legend_items = [
            mpatches.Patch(color=self._get_signal_color(SignalStrength.STRONG), label="强信号"),
            mpatches.Patch(color=self._get_signal_color(SignalStrength.MODERATE), label="中信号"),
            mpatches.Patch(color=self._get_signal_color(SignalStrength.WEAK), label="弱信号"),
        ]
        ax.legend(
            handles=legend_items,
            loc="upper right",
            framealpha=0.9,
            fontsize=8,
        )

        ax.axis("off")
        plt.tight_layout()

        return fig

    def save_figure(self, fig: plt.Figure, filepath: str, dpi: int = 150) -> None:
        """Save a matplotlib figure to file.

        Args:
            fig: Matplotlib Figure to save.
            filepath: Output file path (PNG, PDF, SVG supported).
            dpi: Resolution in dots per inch.
        """
        fig.savefig(filepath, dpi=dpi, bbox_inches="tight", facecolor="white", edgecolor="none")
        plt.close(fig)

    def visualize_all_departments(self) -> dict[str, plt.Figure]:
        """Generate visualizations for all departments.

        Returns:
            Dict mapping department names to Figure objects.
        """
        results = {}

        for dept in self._dept_colors.keys():
            fig = self.visualize_department_subgraph(dept)
            results[dept] = fig

        return results


def main():
    """CLI entry point for graph visualization."""
    parser = argparse.ArgumentParser(
        description="药物-症状知识图谱可视化",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--graph-json",
        required=True,
        help="知识图谱JSON文件路径",
    )
    parser.add_argument(
        "--output",
        help="输出PNG文件路径",
    )
    parser.add_argument(
        "--department",
        help="仅可视化特定科室的子图",
    )
    parser.add_argument(
        "--layout",
        choices=["spring", "kamada_kawai", "circular"],
        default="spring",
        help="图谱布局算法",
    )
    parser.add_argument(
        "--no-labels",
        action="store_true",
        help="隐藏节点标签",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="输出图片分辨率 (DPI)",
    )

    args = parser.parse_args()

    # Load graph from JSON
    import json
    with open(args.graph_json, "r", encoding="utf-8") as f:
        graph_data = json.load(f)

    # Build DrugSymptomGraph
    from ..data.models import ADRSignal, SignalStrength
    from .knowledge_graph import DrugSymptomGraph

    graph = DrugSymptomGraph()
    signals = []

    for item in graph_data.get("signals", []):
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

    graph.build_from_signals(signals)

    # Create visualizer
    visualizer = GraphVisualizer(graph)

    # Generate visualization
    if args.department:
        fig = visualizer.visualize_department_subgraph(
            args.department,
            show_labels=not args.no_labels,
        )
    else:
        fig = visualizer.visualize(
            layout=args.layout,
            show_labels=not args.no_labels,
            show_legend=True,
        )

    # Save output
    if args.output:
        visualizer.save_figure(fig, args.output, dpi=args.dpi)
        print(f"图谱已保存到: {args.output}")
    else:
        # Show file dialog or save to default
        default_output = "knowledge_graph.png"
        visualizer.save_figure(fig, default_output, dpi=args.dpi)
        print(f"图谱已保存到: {default_output}")


if __name__ == "__main__":
    main()
