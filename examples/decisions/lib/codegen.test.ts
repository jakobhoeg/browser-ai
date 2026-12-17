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
    expect(session.includes("signal: creation.signal")).toBe(useAbort);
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

test.each([
  { stop: "abortCreation", useAbort: true, resolvesLate: true },
  { stop: "abortCreation", useAbort: true, resolvesLate: false },
  { stop: "destroySession", useAbort: true, resolvesLate: true },
  { stop: "destroySession", useAbort: false, resolvesLate: true },
] as const)(
  "the generated session ignores superseded work after $stop (signal $useAbort, late success $resolvesLate)",
  async ({ stop, useAbort, resolvesLate }) => {
    const questions = {
      urgent: { type: "boolean", instructions: "Detect a ticket" },
    } as const;
    const lateDestroy = vi.fn();
    const retryDestroy = vi.fn();
    type NativeSession = { destroy: () => void };
    let resolveLate!: (model: NativeSession) => void;
    let rejectLate!: (error: Error) => void;
    const late = new Promise<NativeSession>((resolve, reject) => {
      resolveLate = resolve;
      rejectLate = reject;
    });
    let resolveRetry!: (model: NativeSession) => void;
    const retry = new Promise<NativeSession>((resolve) => {
      resolveRetry = resolve;
    });
    const monitor = new EventTarget();
    const progress = Object.assign(new Event("downloadprogress"), {
      lengthComputable: true,
      loaded: 1,
      total: 2,
    });
    const log = vi.fn();
    const create = vi
      .fn<
        (_options: {
          signal?: AbortSignal;
          monitor?: (target: EventTarget) => void;
        }) => Promise<NativeSession>
      >()
      .mockImplementationOnce((options) => {
        options.monitor?.(monitor);
        return late;
      })
      .mockReturnValueOnce(retry);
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
      const compiled = ts.transpileModule(
        generateSessionCode(questions, useAbort),
        {
          compilerOptions: {
            target: ts.ScriptTarget.ES2022,
            module: ts.ModuleKind.CommonJS,
          },
        },
      );
      runInNewContext(compiled.outputText, {
        exports: snippet,
        AbortController,
        console: { log },
        require: (id: string) => {
          expect(id).toBe("@browser-ai/decisions/ai-sdk");
          return { createBrowserDecisionModel };
        },
      });

      const cancelled = snippet.createSession();
      monitor.dispatchEvent(progress);
      expect(log).toHaveBeenCalledExactlyOnceWith("Downloaded 50%");
      snippet[stop]();
      expect(create.mock.calls[0][0].signal?.aborted).toBe(
        useAbort ? true : undefined,
      );
      monitor.dispatchEvent(progress);
      expect(log).toHaveBeenCalledTimes(1);

      const retried = snippet.createSession();
      expect(create).toHaveBeenCalledTimes(2);
      expect(create.mock.calls[1][0].signal?.aborted).toBe(
        useAbort ? false : undefined,
      );
      if (resolvesLate) resolveLate({ destroy: lateDestroy });
      else rejectLate(new DOMException("Cancelled", "AbortError"));
      await expect(cancelled).resolves.toBeUndefined();
      expect(snippet.getSession()).toBeUndefined();
      expect(lateDestroy).toHaveBeenCalledTimes(resolvesLate ? 1 : 0);

      // Finishing the old attempt must not unlock a second, still-pending attempt.
      await snippet.createSession();
      expect(create).toHaveBeenCalledTimes(2);
      resolveRetry({ destroy: retryDestroy });
      await retried;
      expect(snippet.getSession()).toBeDefined();
      snippet.destroySession();
      expect(snippet.getSession()).toBeUndefined();
      expect(retryDestroy).toHaveBeenCalledTimes(1);
    } finally {
      vi.unstubAllGlobals();
    }
  },
);
