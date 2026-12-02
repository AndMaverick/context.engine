#!/usr/bin/env bash
# Worked example: durable memory, isolation, decay-ranked retrieval, budgeted context, compression with provenance.
set -euo pipefail
cd "$(dirname "$0")/.."
DB="$(mktemp -d)/demo.db"
M="python -m context_engine memory --db $DB"
$M --tenant acme put "Refunds are issued within thirty days of purchase. Refunds need an order id." --importance 3 >/dev/null
$M --tenant acme put "The billing team works from nine to five on weekdays." >/dev/null
$M --tenant acme --session s1 put "Customer in this session asked about a refund for order 1182." --importance 2 >/dev/null
$M --tenant globex put "Globex refund rules differ and must never appear for acme." >/dev/null
echo "== search as acme, session s1"; $M --tenant acme --session s1 search "refund order"
echo "== context under a 30 token budget"; $M --tenant acme --session s1 context "refund order" --budget 30
echo "== compress records 1 and 3 (session s1), then show provenance"
SID=$($M --tenant acme --session s1 compress 1 3); $M --tenant acme --session s1 show "$SID"
echo "== globex asking for an acme record is refused"; $M --tenant globex show 1 || echo "exit $?"
