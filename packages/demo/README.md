# @spanql/demo

A private local package demonstration simulating client-server integration for the SpanQL framework.

---

## Overview

This demonstration illustrates the complete lifecycle of a SpanQL query:
1. **Client compilation**: Uses `@spanql/client` to compile and encode a textual query string to a simulated query URL.
2. **Server-side gateway handler execution**: Uses `@spanql/core` to parse, optimize via a query planner with selectivity tables, execute asynchronously and concurrently, validate, and stitch the data.
3. **Execution Reporting**: Prints out telemetry, task plan configurations, and output nested structures.

---

## How to Run

Before running the demo, ensure you build the project packages from the root workspace directory.

```bash
# In the repository root:
npm run build
```

Then, navigate to this package directory or run the demo script directly:

```bash
# Navigate to the demo directory and run:
cd packages/demo
npm run start
```

---

## Demo Script Structure

* [`index.js`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/demo/index.js): Defines mock databases, sets up resolver functions with simulated delays, configures the `SpanQLClient` (server) and `SpanQLBrowserClient` (client), and executes a nested relational query showcasing selectivity pruning.
* [`schema.spql.yml`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/demo/schema.spql.yml): Schema representation defining `author` and `book` entities.
* [`stats.json`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/demo/stats.json): Selectivity configuration file used by the Query Planner to orient the Execution Plan graph.
