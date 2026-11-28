// Command quickstart runs one fit session with in-process stubs.
package main

import (
	"context"
	"fmt"
	"io"
	"os"

	"hop.top/fit"
)

type advisor struct{}

func (advisor) GenerateAdvice(_ context.Context, _ map[string]any) (*fit.Advice, error) {
	return &fit.Advice{Version: "1.0", Domain: "tax", SteeringText: "Cite sources.", Confidence: 0.8}, nil
}

func (advisor) ModelID() string { return "static" }

type adapter struct{}

func (adapter) Call(_ context.Context, prompt string, _ *fit.Advice) (string, map[string]any, error) {
	return "echo: " + prompt, map[string]any{"model": "echo"}, nil
}

type scorer struct{}

func (scorer) Score(_ string, _ map[string]any) (*fit.Reward, error) {
	return &fit.Reward{
		Score:     fit.Float64Ptr(0.5),
		Breakdown: map[string]float64{"accuracy": 0.5},
	}, nil
}

func run(w io.Writer) error {
	s := fit.NewSession(advisor{}, adapter{}, scorer{})
	res, err := s.Run(context.Background(), "hello", nil)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(w, "output=%s score=%.1f domain=%s\n",
		res.Output, *res.Reward.Score, res.Trace.Advice.Domain)
	return err
}

func main() {
	if err := run(os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
