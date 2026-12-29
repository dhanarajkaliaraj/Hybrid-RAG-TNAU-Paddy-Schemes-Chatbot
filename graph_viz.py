import os
import tempfile
from pyvis.network import Network
from neo4j import GraphDatabase

# Distinct colors for each TNAU Paddy Scheme node label
LABEL_COLORS = {
    "Scheme": "#2E7D32",       # Deep Green
    "Subsidy": "#F9A825",      # Amber/Gold
    "Eligibility": "#1565C0",  # Blue
    "Official": "#C62828",     # Red
    "Component": "#6A1B9A",    # Purple
    "Crop": "#00838F",         # Teal
    "Location": "#EF6C00",     # Orange
}

def fetch_neo4j_subgraph(uri, username, password, database="neo4j", limit=60):
    driver = GraphDatabase.driver(uri, auth=(username, password))
    query = """
    MATCH (n)-[r]->(m)
    RETURN
        coalesce(n.id, elementId(n)) AS src,
        labels(n) AS src_labels,
        type(r) AS rel,
        coalesce(m.id, elementId(m)) AS tgt,
        labels(m) AS tgt_labels
    LIMIT $limit
    """
    with driver.session(database=database) as session:
        records = [record.data() for record in session.run(query, limit=limit)]
    driver.close()
    return records


def build_pyvis_html(records, height="500px"):
    net = Network(height=height, width="100%", bgcolor="#FFFFFF", font_color="#222222", directed=True)
    net.force_atlas_2based(gravity=-50, central_gravity=0.01, spring_length=120)

    added_nodes = set()
    for row in records:
        src = str(row["src"])
        tgt = str(row["tgt"])
        rel = row["rel"]

        src_label = next((l for l in row["src_labels"] if l != "__Entity__"), "Entity")
        tgt_label = next((l for l in row["tgt_labels"] if l != "__Entity__"), "Entity")

        if src not in added_nodes:
            net.add_node(
                src,
                label=src[:30] + ("..." if len(src) > 30 else ""),
                title=f"<b>{src_label}</b>: {src}",
                color=LABEL_COLORS.get(src_label, "#607D8B"),
                size=22 if src_label == "Scheme" else 16
            )
            added_nodes.add(src)

        if tgt not in added_nodes:
            net.add_node(
                tgt,
                label=tgt[:30] + ("..." if len(tgt) > 30 else ""),
                title=f"<b>{tgt_label}</b>: {tgt}",
                color=LABEL_COLORS.get(tgt_label, "#607D8B"),
                size=22 if tgt_label == "Scheme" else 16
            )
            added_nodes.add(tgt)

        net.add_edge(src, tgt, title=rel, label=rel, font={"size": 9, "align": "middle"})

    # Save to a temporary HTML file and return its contents
    with tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode="w", encoding="utf-8") as tmp:
        net.save_graph(tmp.name)
        tmp_path = tmp.name

    with open(tmp_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    os.remove(tmp_path)
    return html_content