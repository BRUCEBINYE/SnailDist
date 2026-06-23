
#!/usr/bin/env python3
"""
compare_categories.py

Compare two taxonomic categories (e.g., two genera) and assess whether they might be merged.
Uses reference database (reference_db_final.pkl).
"""

import argparse
import pickle
import numpy as np
import pandas as pd

# ==================== Helper functions ====================

def load_reference_db(db_path):
    with open(db_path, 'rb') as f:
        return pickle.load(f)

def get_class_id_from_name(name, level, ref_db):
    """Get numeric class ID from scientific name."""
    name_map = ref_db.get('class_names', {}).get(level, {})
    reverse_map = {v: k for k, v in name_map.items()}
    if name in reverse_map:
        return reverse_map[name]
    else:
        # case-insensitive search
        lower_name = name.lower()
        for full_name, id_val in reverse_map.items():
            if full_name.lower() == lower_name:
                return id_val
        return None

def get_class_stats(ref_db, level, class_id):
    """Return internal distance statistics for a class."""
    stats = ref_db['within_distances'][level].get(class_id, {})
    return {
        'n': stats.get('n_samples', 0),
        'mean': stats.get('mean', np.nan),
        'std': stats.get('std', np.nan),
        'p50': stats.get('percentiles', {}).get(50, np.nan),
        'p75': stats.get('percentiles', {}).get(75, np.nan),
        'p90': stats.get('percentiles', {}).get(90, np.nan),
        'p95': stats.get('percentiles', {}).get(95, np.nan),
        'p99': stats.get('percentiles', {}).get(99, np.nan)
    }

def get_centroid(ref_db, level, class_id):
    """Return centroid vector (normalized later)."""
    return ref_db['centroids'][level].get(class_id, None)

def centroid_distance(c1, c2):
    """Cosine distance between two centroid vectors."""
    c1_norm = c1 / (np.linalg.norm(c1) + 1e-12)
    c2_norm = c2 / (np.linalg.norm(c2) + 1e-12)
    return 1 - np.dot(c1_norm, c2_norm)

def get_group_distribution(ref_db, level, group_key=None):
    """
    Retrieve distribution of distances between classes within a higher group.
    For genus level, group_key is family ID; for family level, group_key is order ID.
    Returns a dict with mean, std, percentiles of within-group distances.
    """
    if level == 'genus':
        grouped = ref_db['grouped_centroid_distances']['family_grouped_genus']['by_family']
        global_stats = ref_db['grouped_centroid_distances']['family_grouped_genus']['global_within_family_stats']
    elif level == 'family':
        grouped = ref_db['grouped_centroid_distances']['order_grouped_family']['by_order']
        global_stats = ref_db['grouped_centroid_distances']['order_grouped_family']['global_within_order_stats']
    else:
        grouped = None
        global_stats = None

    if group_key is not None and grouped is not None and group_key in grouped:
        return grouped[group_key]
    else:
        return global_stats   # fallback to global stats

def get_group_level(level):
    """Return the higher taxonomic level for grouping."""
    if level == 'genus':
        return 'family'
    elif level == 'family':
        return 'order'
    else:
        return None

# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description='Compare two taxonomic categories for potential merger.')
    parser.add_argument('--level', required=True, choices=['genus','family','order'], help='Taxonomic level to compare.')
    parser.add_argument('--name1', required=True, help='Name of first category (e.g., "Lymnaea").')
    parser.add_argument('--name2', required=True, help='Name of second category.')
    parser.add_argument('--db_path', default="/data1/yebin/SnailDist/data/reference_db_final.pkl", required=False, help='Path to reference database pickle.')
    parser.add_argument('--group_by', type=int, default=None, help='Optional: numeric ID of higher group (e.g., family ID) to restrict comparison group.')
    parser.add_argument('--group_name', type=str, default=None, help='Optional: name of higher group (e.g., family name) to restrict comparison group.')
    args = parser.parse_args()

    # Load database
    ref_db = load_reference_db(args.db_path)

    # Get class IDs
    id1 = get_class_id_from_name(args.name1, args.level, ref_db)
    id2 = get_class_id_from_name(args.name2, args.level, ref_db)
    if id1 is None or id2 is None:
        print("Error: one or both names not found.")
        return

    # Get stats and centroids
    stats1 = get_class_stats(ref_db, args.level, id1)
    stats2 = get_class_stats(ref_db, args.level, id2)
    cent1 = get_centroid(ref_db, args.level, id1)
    cent2 = get_centroid(ref_db, args.level, id2)
    if cent1 is None or cent2 is None:
        print("Error: centroid missing for one or both classes.")
        return

    # Compute between-class distance
    between_dist = centroid_distance(cent1, cent2)

    # Determine group ID
    group_id = None
    if args.group_name:
        group_level = get_group_level(args.level)
        if group_level is None:
            print("Error: Grouping not supported for order level.")
            return
        group_id = get_class_id_from_name(args.group_name, group_level, ref_db)
        if group_id is None:
            print(f"Error: Group name '{args.group_name}' not found in {group_level} names.")
            return
    elif args.group_by is not None:
        group_id = args.group_by

    # Get reference distribution
    group_stats = get_group_distribution(ref_db, args.level, group_id)

    # Prepare report
    print("\n" + "="*70)
    print(f"Comparison of {args.level.upper()}s: {args.name1} (ID {id1}) vs {args.name2} (ID {id2})")
    print("="*70)

    print("\n--- Within-Class Distances ---")
    print(f"{args.name1}: n={stats1['n']}, mean={stats1['mean']:.4f}, median={stats1['p50']:.4f}, P95={stats1['p95']:.4f}")
    print(f"{args.name2}: n={stats2['n']}, mean={stats2['mean']:.4f}, median={stats2['p50']:.4f}, P95={stats2['p95']:.4f}")

    print("\n--- Between-Class Distance ---")
    print(f"Centroid distance: {between_dist:.4f}")

    # Compare with within-class p50
    p50_avg = (stats1['p50'] + stats2['p50']) / 2
    if between_dist < stats1['p50'] and between_dist < stats2['p50']:
        print(f"\n→ The between-class distance is **smaller** than the MEDIAN of both classes.")
        print("  This suggests the two classes are not more distinct than their own internal extremes.")
    elif between_dist < p50_avg:
        print(f"\n→ The between-class distance is smaller than the average MEDIAN ({p50_avg:.4f}) of the two classes.")
        print("  This weakly supports potential merging.")
    else:
        print(f"\n→ The between-class distance is larger than the MEDIAN of at least one class.")
        print("  This suggests they are likely distinct.")

    # Compare with reference within-group distribution
    if group_stats:
        print("\n--- Reference: Distances among other pairs within the same higher group ---")
        print(f"Mean distance: {group_stats['mean']:.4f} ± {group_stats['std']:.4f}")
        if 'percentiles' in group_stats:
            pct = group_stats['percentiles']
            # Only show available percentiles
            parts = []
            if 5 in pct:
                parts.append(f"P5={pct[5]:.4f}")
            if 25 in pct:
                parts.append(f"P25={pct[25]:.4f}")
            if 50 in pct:
                parts.append(f"P50={pct[50]:.4f}")
            if 95 in pct:
                parts.append(f"P95={pct[95]:.4f}")
            if parts:
                print("Percentiles:", "  ".join(parts))
            else:
                print("No percentile data available.")
        else:
            print("No percentile data available.")

        # Compare with reference within-group distances (if available)
        if 'percentiles' in group_stats:
            p5 = group_stats['percentiles'].get(5)
            p25 = group_stats['percentiles'].get(25)
            if p5 is not None and between_dist < p5:
                print(f"\n→ The between-class distance ({between_dist:.4f}) is **below the 5th percentile** of within-group distances.")
                print("  This is a strong indication that the two classes are unusually close and may be merged.")
            elif p25 is not None and between_dist < p25:
                print(f"\n→ The between-class distance ({between_dist:.4f}) is below the 25th percentile of within-group distances.")
                print("  This suggests they are more similar than typical pairs, supporting possible merging.")
            else:
                print(f"\n→ The between-class distance is within the typical range of within-group distances.")
                print("  No strong evidence for merging.")
        else:
            print("\nNo percentile data available for comparison.")
    else:
        print("\nNo reference within-group distribution available for this level.")

    print("\n" + "="*70)
    print("Recommendation: Based on the above, consider merging only if the between-class distance is")
    print("significantly smaller than both within-class MEDIAN and the reference within-group distances.")
    print("="*70)

if __name__ == '__main__':
    main()



# python 06_compare_categories.py --level genus --name1 "Margarya" --name2 "Cipangopaludina" --db_path /data1/yebin/SnailDist/data/reference_db_final.pkl --group_name "Viviparidae"


