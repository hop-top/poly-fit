import { CompositeScorer, Session } from "@hop-top/fit";
import type { Adapter, Advisor, SessionResult } from "@hop-top/fit";

const advisor: Advisor = {
  async generateAdvice() {
    return { domain: "tax", steering_text: "Cite sources.", confidence: 0.8, version: "1.0" };
  },
  modelId: () => "static",
};

const adapter: Adapter = {
  async call(prompt) {
    return { output: `echo: ${prompt}`, meta: { model: "echo" } };
  },
};

const session = new Session(advisor, adapter, CompositeScorer.composite(["accuracy"]));
// One-shot mode (the default) returns a single result.
const { output, reward, trace } = (await session.run("hello")) as SessionResult;
console.log(`output=${output} score=${reward.score} domain=${trace.advice.domain}`);
