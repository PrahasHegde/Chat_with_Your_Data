import { expect, test } from "vitest";
import { plainPassage } from "./passage";

test("removes emphasis and heading marks but leaves other text alone", () => {
  expect(plainPassage("Guide › 2 Travel › Taxi\n## Meals\n**Limit** is 2 ** 3, snake_case__x")).toBe(
    "Taxi\nMeals\nLimit is 2 ** 3, snake_case__x",
  );
});
