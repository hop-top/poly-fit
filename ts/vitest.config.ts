import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    // Agent-skill snippets import the published name, as an adopter does;
    // resolve it to src/ so they run without a build.
    alias: [
      {
        find: /^@hop-top\/fit$/,
        replacement: fileURLToPath(new URL("./src/index.ts", import.meta.url)),
      },
    ],
  },
  test: {
    include: ["tests/**/*.test.ts", "tests/**/*_test.ts"],
  },
});
