"""
CLI utility to inspect the HR Knowledge Graph.
Usage:
    python utils/inspect_kg.py                     # print stats
    python utils/inspect_kg.py --entity "Annual Leave"
    python utils/inspect_kg.py --doc-id 1
    python utils/inspect_kg.py --export kg_export.json
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from knowledge_rag.knowledge_graph import get_knowledge_graph


def main():
    parser = argparse.ArgumentParser(description="HR Knowledge Graph Inspector")
    parser.add_argument("--entity", type=str, help="Find docs mentioning this entity")
    parser.add_argument("--doc-id", type=int, help="Show cross-doc relations for a doc")
    parser.add_argument("--export", type=str, help="Export graph to JSON file")
    parser.add_argument("--summary", action="store_true", help="Show category summary")
    args = parser.parse_args()

    kg = get_knowledge_graph()

    if args.export:
        out = Path(args.export)
        kg.export_json(out)
        print(f"Graph exported to {out}")
        return

    if args.entity:
        docs = kg.get_related_documents(args.entity)
        print(f"\nDocuments mentioning '{args.entity}':")
        for d in docs:
            print(f"  [{d.get('category','?')}] {d.get('filename')} — {d.get('effective_date')}")
        return

    if args.doc_id:
        related = kg.get_cross_doc_relations(args.doc_id)
        print(f"\nDocuments related to doc ID {args.doc_id}:")
        for r in related:
            print(f"  {r.get('filename')}  (shared: {r.get('shared_entity')})")
        return

    if args.summary:
        summary = kg.get_category_summary()
        print("\nCategory Summary:")
        for cat, info in summary.items():
            print(f"  {cat:20s}  docs={info['documents']}  entities={info['unique_entities']}")
        return

    # Default: print stats
    stats = kg.stats()
    print("\nKnowledge Graph Stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
