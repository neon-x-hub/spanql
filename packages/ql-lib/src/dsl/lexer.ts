import type { DSLToken } from './ast.js';

export function lexSpanQL(input: string): DSLToken[] {
    const tokens: DSLToken[] = [];
    const lines = input.replace(/\r\n?/g, '\n').split('\n');

    // --- ADD THIS CONFIG (choose 2 or 4) ---
    const TAB_SIZE = 2;

    for (let lineIndex = 0; lineIndex < lines.length; lineIndex += 1) {
        const rawLine = lines[lineIndex] ?? '';

        // --- FIX: Expand tabs to spaces BEFORE stripping comments ---
        const expandedLine = rawLine.replace(/\t/g, ' '.repeat(TAB_SIZE));
        const strippedLine = stripComment(expandedLine);

        if (strippedLine.trim().length === 0) {
            continue;
        }

        // Now count spaces on the EXPANDED line
        const indent = strippedLine.match(/^ */)?.[0].length ?? 0;
        const content = strippedLine.slice(indent);
        const colonOffset = findTopLevelColon(content);
        const line = lineIndex + 1;

        tokens.push({ kind: 'indent', value: String(indent), line, column: 1 });

        if (colonOffset === -1) {
            tokens.push({ kind: 'name', value: content.trim(), line, column: indent + 1 });
            tokens.push({ kind: 'newline', value: '\n', line, column: rawLine.length + 1 });
            continue;
        }

        const name = content.slice(0, colonOffset).trim();
        const value = content.slice(colonOffset + 1).trim();
        tokens.push({ kind: 'name', value: name, line, column: indent + 1 });
        tokens.push({ kind: 'colon', value: ':', line, column: indent + colonOffset + 1 });
        if (value.length > 0) {
            tokens.push({ kind: 'value', value, line, column: indent + colonOffset + 2 });
        }
        tokens.push({ kind: 'newline', value: '\n', line, column: rawLine.length + 1 });
    }

    return tokens;
}

function stripComment(line: string): string {
    let inString = false;
    let escaped = false;

    for (let i = 0; i < line.length; i += 1) {
        const char = line[i];
        if (escaped) {
            escaped = false;
            continue;
        }
        if (char === '\\') {
            escaped = true;
            continue;
        }
        if (char === '"') {
            inString = !inString;
            continue;
        }
        if (!inString && char === '#') {
            return line.slice(0, i);
        }
    }

    return line;
}

function findTopLevelColon(content: string): number {
    let inString = false;
    let escaped = false;

    for (let i = 0; i < content.length; i += 1) {
        const char = content[i];
        if (escaped) {
            escaped = false;
            continue;
        }
        if (char === '\\') {
            escaped = true;
            continue;
        }
        if (char === '"') {
            inString = !inString;
            continue;
        }
        if (!inString && char === ':') {
            return i;
        }
    }

    return -1;
}
