package main

import (
	"bytes"
	"context"
	"strings"
	"testing"
)

// TestRootValidates runs kit's startup validation (annotations, Long,
// reserved status, top-level verbs) against the real command tree.
func TestRootValidates(t *testing.T) {
	root := newRoot()
	if err := root.Validate(); err != nil {
		t.Fatalf("root validation failed: %v", err)
	}
}

// TestVersionRunsThroughRealRoot mirrors `fit --version`, the path
// that failed at startup when validation rejected the tree.
func TestVersionRunsThroughRealRoot(t *testing.T) {
	root := newRoot()
	var out bytes.Buffer
	root.Cmd.SetOut(&out)
	root.Cmd.SetErr(&out)
	root.Cmd.SetArgs([]string{"--version"})
	if err := root.Execute(context.Background()); err != nil {
		t.Fatalf("--version: %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "0.1.0") {
		t.Fatalf("version output missing 0.1.0: %q", out.String())
	}
}

func TestStatusSubcommand(t *testing.T) {
	root := newRoot()
	var out bytes.Buffer
	root.Cmd.SetOut(&out)
	root.Cmd.SetErr(&out)
	root.Cmd.SetArgs([]string{"status", "--format", "json"})
	if err := root.Execute(context.Background()); err != nil {
		t.Fatalf("status: %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), `"title": "fit"`) &&
		!strings.Contains(out.String(), `"title":"fit"`) {
		t.Fatalf("status missing fit section: %s", out.String())
	}
}
