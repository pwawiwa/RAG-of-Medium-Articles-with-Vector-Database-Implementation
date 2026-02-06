#!/usr/bin/env python3
"""Merge parquet parts and dedupe using DuckDB (streaming, memory-efficient).

Writes `data/processed/cleaned_all.parquet` with duplicates removed by `url`,
then by `title_hash` if `url` missing.

Usage: python3 scripts/merge_dedupe_parquet.py --src data/processed/cleaned_parquet_full --out data/processed/cleaned_all.parquet
"""
import argparse
from pathlib import Path

import duckdb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True)
    parser.add_argument('--out', default='data/processed/cleaned_all.parquet')
    args = parser.parse_args()

    src = Path(args.src)
    files = sorted([str(p) for p in src.glob('*.parquet')])
    if not files:
        raise SystemExit('No parquet files found in ' + str(src))

    # Build a DuckDB query that reads all parquet files via UNION ALL
    # Use parquet_scan which is efficient and streaming-friendly
    con = duckdb.connect(database=':memory:')
    con.execute('PRAGMA threads=4')

    # Create a view over all files
    file_list = ','.join([f"'{f}'" for f in files])
    query = f"SELECT * FROM parquet_scan([{file_list}])"

    # We'll dedupe by url first (keeping first occurrence), else by title_hash
    # Use row_number partitioning to keep first rows
    dedupe_sql = f'''
    WITH all_rows AS (
        {query}
    ),
    ranked AS (
        SELECT *,
               ROW_NUMBER() OVER (PARTITION BY url ORDER BY url) AS rn_url,
               ROW_NUMBER() OVER (PARTITION BY COALESCE(url,''), title_hash ORDER BY title_hash) AS rn_title
        FROM all_rows
    )
    SELECT * FROM ranked
    WHERE (url IS NOT NULL AND url <> '' AND rn_url = 1)
       OR ((url IS NULL OR url = '') AND rn_title = 1)
    '''

    # Write result to parquet (single file)
    out_path = args.out
    print('Merging', len(files), 'files ->', out_path)
    con.execute(f"COPY ({dedupe_sql}) TO '{out_path}' (FORMAT PARQUET, COMPRESSION 'SNAPPY')")
    # Count rows
    res = con.execute(f"SELECT COUNT(*) FROM parquet_scan('{out_path}')").fetchall()
    print('Wrote', out_path, 'rows=', res[0][0])


if __name__ == '__main__':
    main()
