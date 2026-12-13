[![Tests](https://github.com/sadiqaikas/lci_reduce/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sadiqaikas/lci_reduce/actions/workflows/tests.yml)



lci_reduce

"lci_reduce" is a Python tool for life cycle inventory (LCI) database reduction and LCIA-informed elementary flow prioritisation. It operates directly on openLCA JSON-LD database archives without modifying the original database.

Database reduction

The tool reduces the number of elementary exchanges using a deterministic greedy algorithm based on characterised contributions and a user-defined coverage threshold (τ).

For each process and selected LCIA category, at least τ of the positive and negative characterised contributions is retained separately. Technosphere exchanges, reference exchanges and other database objects are preserved.

The reduced database is exported as an openLCA-compatible JSON-LD ZIP archive.

Elementary flow prioritisation

The tool generates a priority file to support elementary flow mapping during LCI database transfer.

Each elementary flow is ranked according to its maximum local share of characterised contributions across the selected LCIA contexts. The priority file also provides information for estimating bounds on the potential contribution loss associated with groups of unresolved elementary flows.

Usage

Launch the graphical user interface:

python main.py

Both workflows are also accessible through the command-line interface.

Scope

All coverage guarantees are conditional on the selected LCIA categories, resolved characterisation factors and unit conversions. The original database remains unchanged.

