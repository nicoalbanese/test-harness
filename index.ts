import { randomUUID } from 'node:crypto';
import {
  appendFile,
  mkdir,
  readFile,
  readdir,
  stat,
  writeFile,
} from 'node:fs/promises';
import { dirname, join, relative, resolve, sep } from 'node:path';
import {
  stepCountIs,
  streamText,
  tool,
  type LanguageModel,
  type LanguageModelUsage,
  type ModelMessage,
  type TextStreamPart,
  type ToolSet,
} from 'ai';
import { z } from 'zod';

const DEFAULT_SYSTEM_PROMPT = `You are an autonomous agent running inside a harness.

Follow this operating mode:
- Use tools to inspect and change files when needed.
- Keep actions small, safe, and reversible.
- Persist useful long-term notes with append_memory.
- Summarize your final answer clearly.`;

type HarnessStep = {
  stepNumber: number;
  finishReason: string;
  toolCalls: Array<{
    toolName: string;
    toolCallId: string;
  }>;
  usage: LanguageModelUsage;
  textPreview: string;
};

type HarnessRunRecord = {
  runId: string;
  startedAt: string;
  finishedAt: string;
  userInput: string;
  assistantOutput: string;
  steps: HarnessStep[];
  usage: LanguageModelUsage;
  errors: string[];
};

type HarnessSnapshot = {
  sessionId: string;
  createdAt: string;
  updatedAt: string;
  messages: ModelMessage[];
  runs: HarnessRunRecord[];
};

type AgentHarnessOptions = {
  model: LanguageModel;
  workspaceRoot?: string;
  sessionId?: string;
  maxSteps?: number;
  systemPrompt?: string;
};

type AgentRunOptions = {
  onToken?: (token: string) => void;
  onStreamPart?: (part: TextStreamPart<ToolSet>) => void;
};

type AgentRunResult = {
  sessionId: string;
  text: string;
  usage: LanguageModelUsage;
  steps: HarnessStep[];
  errors: string[];
};

class StreamTextAgentHarness {
  private readonly model: LanguageModel;
  private readonly workspaceRoot: string;
  private readonly sessionFile: string;
  private readonly maxSteps: number;
  private readonly systemPrompt: string;
  private readonly tools: ReturnType<typeof createHarnessTools>;

  private readonly createdAt: string;
  private messages: ModelMessage[];
  private runs: HarnessRunRecord[];

  private constructor(params: {
    model: LanguageModel;
    workspaceRoot: string;
    sessionId: string;
    sessionFile: string;
    maxSteps: number;
    systemPrompt: string;
    createdAt: string;
    messages: ModelMessage[];
    runs: HarnessRunRecord[];
  }) {
    this.model = params.model;
    this.workspaceRoot = params.workspaceRoot;
    this.sessionId = params.sessionId;
    this.sessionFile = params.sessionFile;
    this.maxSteps = params.maxSteps;
    this.systemPrompt = params.systemPrompt;
    this.createdAt = params.createdAt;
    this.messages = params.messages;
    this.runs = params.runs;
    this.tools = createHarnessTools(this.workspaceRoot);
  }

  readonly sessionId: string;

  static async create(options: AgentHarnessOptions): Promise<StreamTextAgentHarness> {
    const workspaceRoot = resolve(options.workspaceRoot ?? process.cwd());
    const sessionId = options.sessionId ?? randomUUID();
    const sessionFile = resolve(
      workspaceRoot,
      '.harness',
      'sessions',
      `${sessionId}.json`,
    );

    const existing = await loadSnapshot(sessionFile);

    return new StreamTextAgentHarness({
      model: options.model,
      workspaceRoot,
      sessionId,
      sessionFile,
      maxSteps: options.maxSteps ?? 6,
      systemPrompt: options.systemPrompt ?? DEFAULT_SYSTEM_PROMPT,
      createdAt: existing?.createdAt ?? new Date().toISOString(),
      messages: existing?.messages ?? [],
      runs: existing?.runs ?? [],
    });
  }

  async run(userInput: string, options: AgentRunOptions = {}): Promise<AgentRunResult> {
    const trimmedInput = userInput.trim();

    if (trimmedInput.length === 0) {
      throw new Error('userInput must not be empty.');
    }

    const startedAt = new Date().toISOString();
    const stepTrace: HarnessStep[] = [];
    const errors: string[] = [];

    this.messages.push({ role: 'user', content: trimmedInput });

    const result = streamText({
      model: this.model,
      system: this.systemPrompt,
      messages: this.messages,
      tools: this.tools,
      stopWhen: stepCountIs(this.maxSteps),
      includeRawChunks: true,
      onStepFinish: ({ stepNumber, finishReason, toolCalls, usage, text }) => {
        stepTrace.push({
          stepNumber,
          finishReason,
          usage,
          textPreview: text.slice(0, 200),
          toolCalls: toolCalls.map((toolCall) => ({
            toolName: toolCall.toolName,
            toolCallId: toolCall.toolCallId,
          })),
        });
      },
    });

    let text = '';

    for await (const part of result.fullStream) {
      options.onStreamPart?.(part);

      if (part.type === 'text-delta') {
        text += part.text;
        options.onToken?.(part.text);
        continue;
      }

      if (part.type === 'error') {
        const formattedError = formatUnknownError(part.error);

        if (!errors.includes(formattedError)) {
          errors.push(formattedError);
        }
      }

      if (part.type === 'abort' && part.reason) {
        errors.push(`Abort: ${part.reason}`);
      }
    }

    const response = await result.response;
    const usage = await result.totalUsage;

    this.messages.push(...response.messages);

    const runRecord: HarnessRunRecord = {
      runId: randomUUID(),
      startedAt,
      finishedAt: new Date().toISOString(),
      userInput: trimmedInput,
      assistantOutput: text,
      steps: stepTrace,
      usage,
      errors,
    };

    this.runs.push(runRecord);
    await this.saveSnapshot();

    return {
      sessionId: this.sessionId,
      text,
      usage,
      steps: stepTrace,
      errors,
    };
  }

  getTranscript(): ModelMessage[] {
    return [...this.messages];
  }

  private async saveSnapshot(): Promise<void> {
    const snapshot: HarnessSnapshot = {
      sessionId: this.sessionId,
      createdAt: this.createdAt,
      updatedAt: new Date().toISOString(),
      messages: this.messages,
      runs: this.runs,
    };

    await mkdir(dirname(this.sessionFile), { recursive: true });
    await writeFile(this.sessionFile, JSON.stringify(snapshot, null, 2), 'utf8');
  }
}

function createHarnessTools(workspaceRoot: string) {
  const memoryFile = resolve(workspaceRoot, '.harness', 'memory.md');

  return {
    list_files: tool({
      description: 'List files and directories in the workspace.',
      inputSchema: z.object({
        path: z
          .string()
          .default('.')
          .describe('Relative directory path from the workspace root.'),
        recursive: z
          .boolean()
          .default(false)
          .describe('Whether to recursively walk child directories.'),
        maxEntries: z
          .number()
          .int()
          .min(1)
          .max(200)
          .default(50)
          .describe('Maximum number of entries to return.'),
      }),
      execute: async ({ path, recursive, maxEntries }) => {
        const startDirectory = resolveInWorkspace(workspaceRoot, path);
        const entries: Array<{ path: string; kind: 'file' | 'directory'; sizeBytes?: number }> = [];

        const walk = async (currentDirectory: string, depth: number): Promise<void> => {
          if (entries.length >= maxEntries) {
            return;
          }

          const children = await readdir(currentDirectory, { withFileTypes: true });
          children.sort((left, right) => left.name.localeCompare(right.name));

          for (const child of children) {
            if (entries.length >= maxEntries) {
              return;
            }

            const absolutePath = join(currentDirectory, child.name);
            const workspacePath = toWorkspaceRelativePath(workspaceRoot, absolutePath);

            if (child.isDirectory()) {
              entries.push({ path: workspacePath, kind: 'directory' });

              if (recursive && depth < 4) {
                await walk(absolutePath, depth + 1);
              }

              continue;
            }

            if (child.isFile()) {
              const fileStats = await stat(absolutePath);
              entries.push({
                path: workspacePath,
                kind: 'file',
                sizeBytes: fileStats.size,
              });
            }
          }
        };

        await walk(startDirectory, 0);

        return {
          root: toWorkspaceRelativePath(workspaceRoot, startDirectory),
          truncated: entries.length >= maxEntries,
          entries,
        };
      },
    }),

    read_file: tool({
      description: 'Read a UTF-8 text file from the workspace.',
      inputSchema: z.object({
        path: z.string().describe('Relative file path from the workspace root.'),
        startLine: z
          .number()
          .int()
          .min(1)
          .optional()
          .describe('1-based start line.'),
        endLine: z
          .number()
          .int()
          .min(1)
          .optional()
          .describe('1-based end line.'),
      }),
      execute: async ({ path, startLine, endLine }) => {
        const absolutePath = resolveInWorkspace(workspaceRoot, path);
        const content = await readFile(absolutePath, 'utf8');
        const lines = content.split(/\r?\n/);

        const start = startLine ?? 1;
        const end = Math.min(endLine ?? lines.length, lines.length);

        if (start > end) {
          return {
            path,
            totalLines: lines.length,
            content: '',
          };
        }

        const snippet = lines
          .slice(start - 1, end)
          .map((line, index) => `${start + index}: ${line}`)
          .join('\n');

        return {
          path,
          totalLines: lines.length,
          startLine: start,
          endLine: end,
          content: snippet,
        };
      },
    }),

    write_file: tool({
      description: 'Create or overwrite a UTF-8 text file in the workspace.',
      inputSchema: z.object({
        path: z.string().describe('Relative file path from the workspace root.'),
        content: z.string().describe('New file content.'),
      }),
      execute: async ({ path, content }) => {
        const absolutePath = resolveInWorkspace(workspaceRoot, path);
        await mkdir(dirname(absolutePath), { recursive: true });
        await writeFile(absolutePath, content, 'utf8');

        return {
          path,
          bytesWritten: Buffer.byteLength(content, 'utf8'),
        };
      },
    }),

    append_memory: tool({
      description: 'Append a durable memory note for future runs.',
      inputSchema: z.object({
        note: z.string().describe('Short durable memory note.'),
      }),
      execute: async ({ note }) => {
        await mkdir(dirname(memoryFile), { recursive: true });
        const line = `- ${new Date().toISOString()} ${note.trim()}\n`;
        await appendFile(memoryFile, line, 'utf8');

        return {
          memoryFile: toWorkspaceRelativePath(workspaceRoot, memoryFile),
          added: line.trim(),
        };
      },
    }),

    read_memory: tool({
      description: 'Read durable memory notes captured by append_memory.',
      inputSchema: z.object({}),
      execute: async () => {
        if (!(await pathExists(memoryFile))) {
          return {
            memoryFile: toWorkspaceRelativePath(workspaceRoot, memoryFile),
            exists: false,
            content: '',
          };
        }

        const content = await readFile(memoryFile, 'utf8');

        return {
          memoryFile: toWorkspaceRelativePath(workspaceRoot, memoryFile),
          exists: true,
          content,
        };
      },
    }),
  };
}

function resolveInWorkspace(workspaceRoot: string, targetPath: string): string {
  const absoluteWorkspaceRoot = resolve(workspaceRoot);
  const candidate = resolve(absoluteWorkspaceRoot, targetPath);

  if (
    candidate !== absoluteWorkspaceRoot &&
    !candidate.startsWith(`${absoluteWorkspaceRoot}${sep}`)
  ) {
    throw new Error(`Path "${targetPath}" escapes workspace root.`);
  }

  return candidate;
}

function toWorkspaceRelativePath(workspaceRoot: string, absolutePath: string): string {
  const relativePath = relative(workspaceRoot, absolutePath);

  if (relativePath.length === 0) {
    return '.';
  }

  return relativePath.split(sep).join('/');
}

async function pathExists(targetPath: string): Promise<boolean> {
  try {
    await stat(targetPath);
    return true;
  } catch {
    return false;
  }
}

async function loadSnapshot(sessionFile: string): Promise<HarnessSnapshot | undefined> {
  if (!(await pathExists(sessionFile))) {
    return undefined;
  }

  const raw = await readFile(sessionFile, 'utf8');
  const parsed = JSON.parse(raw) as HarnessSnapshot;

  if (!Array.isArray(parsed.messages) || !Array.isArray(parsed.runs)) {
    throw new Error(`Session file ${sessionFile} is malformed.`);
  }

  return parsed;
}

function formatUnknownError(error: unknown): string {
  if (error instanceof Error) {
    return `${error.name}: ${error.message}`;
  }

  try {
    return JSON.stringify(error);
  } catch {
    return String(error);
  }
}

function parsePositiveInt(value: string | undefined): number | undefined {
  if (!value) {
    return undefined;
  }

  const parsed = Number.parseInt(value, 10);

  if (!Number.isFinite(parsed) || parsed <= 0) {
    return undefined;
  }

  return parsed;
}

async function runCli(): Promise<void> {
  const userInput = process.argv.slice(2).join(' ').trim();

  if (userInput.length === 0) {
    console.log('Usage: bun run index.ts "<task>"');
    console.log('');
    console.log('Environment variables:');
    console.log('  AI_MODEL         Model id (default: openai/gpt-4o-mini)');
    console.log('  AGENT_SESSION_ID Reuse an existing harness session');
    console.log('  AGENT_MAX_STEPS  Max streamText loop steps per run (default: 6)');
    return;
  }

  const model = (process.env.AI_MODEL ?? 'openai/gpt-4o-mini') as LanguageModel;
  const maxSteps = parsePositiveInt(process.env.AGENT_MAX_STEPS) ?? 6;

  const harness = await StreamTextAgentHarness.create({
    model,
    sessionId: process.env.AGENT_SESSION_ID,
    maxSteps,
    workspaceRoot: process.cwd(),
  });

  process.stdout.write(`session: ${harness.sessionId}\n\nassistant> `);

  const result = await harness.run(userInput, {
    onToken: (token) => {
      process.stdout.write(token);
    },
  });

  process.stdout.write('\n\n');
  process.stdout.write(
    `usage: input=${result.usage.inputTokens ?? 0} output=${result.usage.outputTokens ?? 0} total=${result.usage.totalTokens ?? 0}\n`,
  );

  if (result.errors.length > 0) {
    process.stdout.write(`errors: ${result.errors.join(' | ')}\n`);
  }
}

if (import.meta.main) {
  runCli().catch((error) => {
    console.error(formatUnknownError(error));
    process.exitCode = 1;
  });
}

export { StreamTextAgentHarness, type AgentHarnessOptions, type AgentRunResult };