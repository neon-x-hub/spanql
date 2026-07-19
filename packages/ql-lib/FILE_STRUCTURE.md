```
@spanql/ql-lib/
├── .gitignore
├── package.json
├── tsconfig.json
├── README.md
├── src/
│   ├── index.ts                # Unified public API matrix exports
│   │
│   ├── types/                  # Internal and public ambient/shared types
│   │   └── index.ts
│   │
│   ├── schema/                 # Schema Parsing & Validation Subsystem
│   │   ├── index.ts
│   │   ├── parser.ts           # AST generation from schema.spql.yml
│   │   ├── validator.ts        # Enforces lexical limits (No dots, no reserved terms)
│   │   └── rules/
│   │       ├── reserved-words.ts
│   │       └── character-guard.ts
│   │
│   ├── dsl/                    # NEW: Query Language DSL Parser Subsystem
│   │   ├── index.ts            # Public query parsing entry points
│   │   ├── lexer.ts            # Tokenizes the YAML-inspired query text
│   │   ├── parser.ts           # Converts tokens into an un-hydrated Query AST
│   │   └── ast.ts              # Type definitions for the Query DSL nodes
│   │
│   ├── gns/                    # Global Name Space Matrix Subsystem
│   │   ├── index.ts
│   │   ├── registry.ts         # Static Slot Mapping Registry
│   │   └── constants.ts        # Modifiers definitions ('_limit', '_offset', '_filter')
│   │
│   ├── encoder/                # Serialization Engine (Consumes DSL AST + GNS -> Wire Protocol)
│   │   ├── index.ts
│   │   ├── bitmask.ts
│   │   └── parameter-map.ts
│   │
│   ├── decoder/                # Deserialization Engine (Wire Protocol -> Query Graph)
│   │   ├── index.ts
│   │   ├── topology.ts
│   │   └── lookahead-parser.ts
│   │
│   └── utils/
│       ├── base64.ts
│       └── string.ts
│
└── tests/
    ├── schema-validator.test.ts
    ├── dsl-parser.test.ts       # NEW: Verifies tokenization and query AST generation
    ├── gns.test.ts
    ├── encoder.test.ts
    ├── decoder.test.ts
    └── lookahead-parser.test.ts
```
