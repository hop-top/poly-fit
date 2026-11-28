package main

import (
	"bytes"
	"os"
	"testing"
)

func TestQuickstart(t *testing.T) {
	want, err := os.ReadFile("quickstart.expected")
	if err != nil {
		t.Fatal(err)
	}
	var got bytes.Buffer
	if err := run(&got); err != nil {
		t.Fatal(err)
	}
	if got.String() != string(want) {
		t.Fatalf("got %q, want %q", got.String(), want)
	}
}
