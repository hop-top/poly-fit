"""One fit session with in-process stubs; prints one line."""

from fit.adapters.base import Adapter
from fit.advisor import Advisor
from fit.reward import CompositeScorer
from fit.session import Session
from fit.types import Advice


class StaticAdvisor(Advisor):
    def generate_advice(self, context):
        return Advice(domain="tax", steering_text="Cite sources.", confidence=0.8)

    def model_id(self):
        return "static"


class EchoAdapter(Adapter):
    def call(self, prompt, advice):
        return f"echo: {prompt}", {"model": "echo"}


def main() -> None:
    scorer = CompositeScorer.composite(["accuracy"])
    session = Session(StaticAdvisor(), EchoAdapter(), scorer)
    output, reward, trace = session.run("hello")
    print(f"output={output} score={reward.score} domain={trace.advice.domain}")


if __name__ == "__main__":
    main()
