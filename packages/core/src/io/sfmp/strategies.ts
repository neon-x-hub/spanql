import { readFile } from 'node:fs/promises';
import { exec } from 'node:child_process';
import { promisify } from 'node:util';
import type { SelectivityMap } from './types.js';

const execAsync = promisify(exec);

export interface SelectivityRefreshStrategy {
  /**
   * Refreshes the selectivity map source and returns the updated map.
   * @param mapPath - The path to the file holding the selectivity map on disk.
   */
  refresh(mapPath: string): Promise<SelectivityMap>;
}

export class ScriptRefreshStrategy implements SelectivityRefreshStrategy {
  private scriptPath: string;

  constructor(scriptPath: string) {
    this.scriptPath = scriptPath;
  }

  async refresh(mapPath: string): Promise<SelectivityMap> {
    const isTs = this.scriptPath.endsWith('.ts');
    const command = isTs
      ? `npx tsx "${this.scriptPath}"`
      : `node "${this.scriptPath}"`;

    await execAsync(command);

    const content = await readFile(mapPath, 'utf-8');
    return JSON.parse(content);
  }
}
