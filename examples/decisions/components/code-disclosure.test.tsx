// @vitest-environment jsdom

import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, test, vi } from "vitest";
import * as codegen from "@/lib/codegen";
import { DecisionsPlayground } from "./decisions-playground";

function changeInput(field: HTMLTextAreaElement, text: string) {
  act(() => {
    Object.getOwnPropertyDescriptor(
      HTMLTextAreaElement.prototype,
      "value",
    )?.set?.call(field, text);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

async function toggle(drawer: HTMLDetailsElement) {
  await act(async () => {
    const toggled = new Promise<void>((resolve) => {
      drawer.addEventListener("toggle", () => resolve(), { once: true });
    });
    drawer.querySelector("summary")!.click();
    await toggled;
  });
}

test("generates only open code drawers and updates them as their inputs change", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const availability = vi.spyOn(codegen, "generateAvailabilityCode");
  const session = vi.spyOn(codegen, "generateSessionCode");
  const execution = vi.spyOn(codegen, "generateExecutionCode");
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);

  try {
    act(() => root.render(<DecisionsPlayground />));
    const [availabilityDrawer, sessionDrawer, executionDrawer] =
      container.querySelectorAll<HTMLDetailsElement>("details.code-disclosure");
    const input =
      container.querySelector<HTMLTextAreaElement>("#decision-input")!;

    changeInput(input, "Closed drawer input");
    expect(container.querySelector(".code-disclosure pre")).toBeNull();
    expect(availability).not.toHaveBeenCalled();
    expect(session).not.toHaveBeenCalled();
    expect(execution).not.toHaveBeenCalled();

    await toggle(availabilityDrawer);
    expect(availability).toHaveBeenCalledTimes(1);
    expect(availabilityDrawer.querySelector("pre")?.textContent).toContain(
      "getBrowserDecisionModelAvailability",
    );
    changeInput(input, "Current input");
    expect(availability).toHaveBeenCalledTimes(1);
    expect(execution).not.toHaveBeenCalled();

    await toggle(sessionDrawer);
    expect(session).toHaveBeenCalledTimes(1);
    expect(sessionDrawer.querySelector("pre")?.textContent).toContain(
      "createBrowserDecisionModel",
    );

    await toggle(executionDrawer);
    expect(execution).toHaveBeenCalledTimes(1);
    expect(executionDrawer.querySelector("pre")?.textContent).toContain(
      "Current input",
    );
    changeInput(input, "Updated input");
    expect(execution).toHaveBeenCalledTimes(2);
    expect(executionDrawer.querySelector("pre")?.textContent).toContain(
      "Updated input",
    );
    expect(availability).toHaveBeenCalledTimes(1);
    expect(session).toHaveBeenCalledTimes(1);

    changeInput(input, "");
    expect(input.getAttribute("aria-invalid")).toBe("true");
    expect(executionDrawer.querySelector("pre")).toBeNull();
    expect(executionDrawer.textContent).toContain("Fix the validation errors");
    expect(execution).toHaveBeenCalledTimes(2);

    await toggle(executionDrawer);
    changeInput(input, "Edited while closed");
    expect(execution).toHaveBeenCalledTimes(2);
    await toggle(executionDrawer);
    expect(executionDrawer.querySelector("pre")?.textContent).toContain(
      "Edited while closed",
    );
  } finally {
    act(() => root.unmount());
    container.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  }
});
