import type { DSLDocument, DSLNode } from './ast.js';
import { lexSpanQL } from './lexer.js';

interface ParsedLine {
    indent: number;
    name: string;
    hasColon: boolean;
    value: string | null;
    line: number;
}

export function parseSpanQL(input: string): DSLDocument {
    const lines = tokensToLines(input);
    if (lines.length === 0) {
        throw new SyntaxError('SpanQL document is empty.');
    }

    const first = lines[0];
    if (!first.hasColon || first.value !== null) {
        throw new SyntaxError('SpanQL document must start with a root block.');
    }

    const root = first.name;
    const rootNode: DSLNode = {
        name: root,
        path: root,
        kind: 'branch',
        value: null,
        children: [],
    };
    const stack: Array<{ indent: number; node: DSLNode }> = [
        { indent: first.indent, node: rootNode },
    ];

    let prevIndent = first.indent;
    let prevWasBranch = true;

    for (let i = 1; i < lines.length; i += 1) {
        const line = lines[i] as ParsedLine;

        // Validate that we don't indent deeper under a non‑branch line
        if (line.indent > prevIndent && !prevWasBranch) {
            throw new SyntaxError(
                `Invalid indentation before "${line.name}" at line ${line.line}. Cannot indent deeper than a non-branch line.`
            );
        }

        while (stack.length > 0 && line.indent <= stack[stack.length - 1]!.indent) {
            stack.pop();
        }

        const parent = stack[stack.length - 1];
        if (!parent) {
            throw new SyntaxError(
                `Invalid indentation before "${line.name}" at line ${line.line}.`
            );
        }

        const path = `${parent.node.path}.${line.name}`;
        const node: DSLNode = {
            name: line.name,
            path,
            kind: classifyLine(line),
            value: line.value === null ? null : parseLiteral(line.value),
            children: [],
        };

        parent.node.children.push(node);

        const isBranch = line.hasColon && line.value === null;
        if (isBranch) {
            stack.push({ indent: line.indent, node });
        }

        prevIndent = line.indent;
        prevWasBranch = isBranch;
    }

    return { root, entries: rootNode.children };
}

function tokensToLines(input: string): ParsedLine[] {
    const tokens = lexSpanQL(input);
    const lines: ParsedLine[] = [];

    for (let i = 0; i < tokens.length;) {
        const indentToken = tokens[i++];
        const nameToken = tokens[i++];

        if (!indentToken || !nameToken ||
            indentToken.kind !== 'indent' || nameToken.kind !== 'name') {
            const culprit = nameToken ?? indentToken ?? tokens[i];
            const loc = culprit
                ? ` at line ${culprit.line}, column ${culprit.column}`
                : '';
            throw new SyntaxError(`Invalid SpanQL token stream${loc}. Expected indent/name.`);
        }

        // Reject empty field names
        if (nameToken.value.trim() === '') {
            throw new SyntaxError(
                `Empty field name at line ${nameToken.line}, column ${nameToken.column}.`
            );
        }

        let hasColon = false;
        let value: string | null = null;

        if (tokens[i]?.kind === 'colon') {
            hasColon = true;
            i += 1;
        }

        if (tokens[i]?.kind === 'value') {
            value = tokens[i]!.value;
            i += 1;
        }

        if (tokens[i]?.kind !== 'newline') {
            const next = tokens[i];
            const loc = next
                ? ` at line ${next.line}, column ${next.column}`
                : ' at end of file';
            throw new SyntaxError(
                `Expected newline after "${nameToken.value}"${loc}.`
            );
        }
        i += 1;

        lines.push({
            indent: Number(indentToken.value),
            name: nameToken.value,
            hasColon,
            value,
            line: nameToken.line,
        });
    }

    return lines;
}

function classifyLine(line: ParsedLine): DSLNode['kind'] {
    if (line.name.startsWith('_')) {
        return 'modifier';
    }
    if (line.hasColon && line.value === null) {
        return 'branch';
    }
    if (line.hasColon) {
        return 'predicate';
    }
    return 'selection';
}

function parseLiteral(value: string): string | number | boolean | null {
    if (value === 'null') return null;
    if (value === 'true') return true;
    if (value === 'false') return false;
    if (/^-?\d+(?:\.\d+)?$/.test(value)) return Number(value);

    // Handle quoted strings with JSON.parse (handles \n, \t, \u, \", \\, etc.)
    if (value.startsWith('"') && value.endsWith('"')) {
        try {
            return JSON.parse(value);
        } catch {
            // Fallback to raw content (without surrounding quotes) if parsing fails
            return value.slice(1, -1);
        }
    }

    // Unquoted strings – keep as is
    return value;
}
