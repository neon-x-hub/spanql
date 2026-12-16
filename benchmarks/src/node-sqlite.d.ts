declare module 'node:sqlite' {
  export interface StatementSync {
    all(...params: (string | number | null)[]): Record<string, any>[];
    get(...params: (string | number | null)[]): Record<string, any> | undefined;
    run(...params: (string | number | null)[]): { changes: number; lastInsertRowid: number | bigint };
  }

  export class DatabaseSync {
    constructor(location: string);
    exec(sql: string): void;
    prepare(sql: string): StatementSync;
    close(): void;
  }
}
