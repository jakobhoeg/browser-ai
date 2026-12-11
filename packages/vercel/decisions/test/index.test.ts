import { expect, test } from "vitest";

test("imports the direct entry point in Node.js", async () => {
  await expect(import("../src/index")).resolves.toBeDefined();
});
