import { dump as yamlDump, load as yamlLoad, JSON_SCHEMA } from "js-yaml";

export function dump(obj: unknown): string {
  return yamlDump(obj, { lineWidth: -1, noRefs: true, schema: JSON_SCHEMA });
}

export function load(text: string): unknown {
  return yamlLoad(text, { schema: JSON_SCHEMA });
}
