import path from "node:path";
import { runInNewContext } from "node:vm";
import { createBrowserDecisionModel } from "@browser-ai/decisions/ai-sdk";
import ts from "typescript";
import { expect, test, vi } from "vitest";
import {
  generateAvailabilityCode,
  generateExecutionCode,
  generateSessionCode,
} from "./codegen";
import { parseInputState, validateQuestions } from "./schema";

test.each([true, false])(
  "generates valid browser modules with cancellation %s",
  (useAbort) => {
    const questions = validateQuestions(
      JSON.parse(
        '{"__proto__":{"type":"boolean","instructions":"Detect a ticket"}}',
      ),
    );
    const state = parseInputState("json", '[{"__proto__":"ticket"}]');
    const modules = new Map([
      [path.resolve("availability.ts"), generateAvailabilityCode(questions)],
      [path.resolve("session.ts"), generateSessionCode(questions, useAbort)],
      [path.resolve("decide.ts"), generateExecutionCode(state, useAbort)],
    ]);
    const options: ts.CompilerOptions = {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.ESNext,
      moduleResolution: ts.ModuleResolutionKind.Bundler,
      strict: true,
      noEmit: true,
      skipLibCheck: true,
    };
    const host = ts.createCompilerHost(options);
    const originalExists = host.fileExists.bind(host);
    const originalSource = host.getSourceFile.bind(host);
    host.fileExists = (filename) =>
      modules.has(filename) || originalExists(filename);
    host.getSourceFile = (
      filename,
      languageVersion,
      onError,
      shouldCreateNewSourceFile,
    ) => {
      const source = modules.get(filename);
      return source === undefined
        ? originalSource(
            filename,
            languageVersion,
            onError,
            shouldCreateNewSourceFile,
          )
        : ts.createSourceFile(filename, source, languageVersion);
    };
    const program = ts.createProgram([...modules.keys()], options, host);
    expect(
      ts
        .getPreEmitDiagnostics(program)
        .map((diagnostic) =>
          ts.flattenDiagnosticMessageText(diagnostic.messageText, "\n"),
        ),
    ).toEqual([]);

    const session = generateSessionCode(questions, useAbort);
    const execution = generateExecutionCode(state, useAbort);
    expect(session).toContain('["__proto__"]');
    expect(execution).toContain('["__proto__"]');
    expect(execution).toContain('from "./session"');
    expect(execution).not.toContain(".destroy(");
    expect(session.includes("signal: controller.signal")).toBe(useAbort);
    expect(execution.includes("abortSignal: requestController.signal")).toBe(
      useAbort,
    );
  },
);

test("includes the current questions and emits text as a string", () => {
  const questions = {
    urgent: { type: "boolean", instructions: "Updated instructions" },
  } as const;
  expect(generateAvailabilityCode(questions)).toContain("Updated instructions");
  expect(generateExecutionCode("one\ntwo", false)).toContain('= "one\\ntwo"');
});

test("the generated session destroys a model that arrives after Abort and allows a retry", async () => {
  const questions = {
    urgent: { type: "boolean", instructions: "Detect a ticket" },
  } as const;
  const lateDestroy = vi.fn();
  const retryDestroy = vi.fn();
  let resolveLate!: (model: { destroy: () => void }) => void;
  const late = new Promise<{ destroy: () => void }>((resolve) => {
    resolveLate = resolve;
  });
  const create = vi
    .fn<
      (_options: { signal?: AbortSignal }) => Promise<{ destroy: () => void }>
    >()
    .mockReturnValueOnce(late)
    .mockResolvedValueOnce({ destroy: retryDestroy });
  vi.stubGlobal("window", {
    DecisionModel: Object.assign(class {}, {
      create,
      availability: async () => "available",
    }),
  });

  try {
    const snippet = {} as {
      createSession: () => Promise<void>;
      abortCreation: () => void;
      getSession: () => unknown;
      destroySession: () => void;
    };
    const compiled = ts.transpileModule(generateSessionCode(questions, true), {
      compilerOptions: {
        target: ts.ScriptTarget.ES2022,
        module: ts.ModuleKind.CommonJS,
      },
    });
    runInNewContext(compiled.outputText, {
      exports: snippet,
      AbortController,
      require: (id: string) => {
        expect(id).toBe("@browser-ai/decisions/ai-sdk");
        return { createBrowserDecisionModel };
      },
    });

    const cancelled = snippet.createSession();
    snippet.abortCreation();
    expect(create.mock.calls[0][0].signal?.aborted).toBe(true);
    resolveLate({ destroy: lateDestroy });
    await cancelled;
    expect(snippet.getSession()).toBeUndefined();
    expect(lateDestroy).toHaveBeenCalledTimes(1);

    await snippet.createSession();
    expect(snippet.getSession()).toBeDefined();
    expect(create.mock.calls[1][0].signal?.aborted).toBe(false);
    snippet.destroySession();
    expect(retryDestroy).toHaveBeenCalledTimes(1);
  } finally {
    vi.unstubAllGlobals();
  }
});
