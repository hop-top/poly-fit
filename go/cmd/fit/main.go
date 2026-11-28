// Package main provides the fit CLI — a tool for training small advisor
// models to steer black-box LLMs.
//
// Commands:
//
//	fit serve  — start advisor HTTP server
//	fit eval   — run evaluation against a dataset
//	fit trace  — inspect/convert trace files
package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"github.com/spf13/cobra"
	speccli "hop.top/kit/go/ai/toolspec/cli"
	"hop.top/kit/go/console/cli"
	"hop.top/kit/go/console/log"
	"hop.top/kit/go/core/xdg"
	"hop.top/kit/go/runtime/bus"
	sqlitebus "hop.top/kit/go/runtime/bus/sqlite"
)

// appBus is the application-wide event bus for trace lifecycle events.
var appBus bus.Bus

func main() {
	root := newRoot()

	if err := root.Execute(context.Background()); err != nil {
		if appBus != nil {
			_ = appBus.Close(context.Background())
		}
		os.Exit(1)
	}
	if appBus != nil {
		_ = appBus.Close(context.Background())
	}
}

// newRoot builds the fully wired fit command tree. Split from main so
// tests can run the real root, including kit's startup validation.
func newRoot() *cli.Root {
	root := cli.New(cli.Config{
		Name:    "fit",
		Version: "0.1.0-alpha.0", // x-release-please-version
		Short:   "Train small advisor models to steer black-box LLMs",
	}, cli.WithStatus(cli.StatusConfig{ExtraEnvKeys: []string{"FIT_*"}}))
	root.RegisterStatusProvider("fit", fitStatusProvider)

	// Load layered config; errors are non-fatal (defaults apply).
	if err := LoadConfig(); err != nil {
		logger := log.New(root.Viper)
		logger.Warn("config load failed, using defaults", "err", err)
	}

	// Persistent flags for bus adapter selection.
	cfg := Config()
	root.Cmd.PersistentFlags().String("bus", cfg.Bus,
		`event bus adapter: "memory" or "sqlite"`)
	root.Cmd.PersistentFlags().String("bus-path", cfg.BusPath,
		"SQLite bus database path (default ~/.local/share/fit/events.db)")

	// Init app-wide event bus after flags are parsed.
	root.Cmd.PersistentPreRunE = func(cmd *cobra.Command, args []string) error {
		var err error
		appBus, err = initBus(cmd)
		return err
	}

	serve := serveCmd(root)
	eval := evalCmd(root)
	trace := traceCmd(root)

	root.Cmd.AddCommand(serve)
	root.Cmd.AddCommand(eval)
	root.Cmd.AddCommand(trace)

	registerCompletions(root.Cmd, serve, eval, trace)

	loadAliases(root)

	// `spec` + `spec coverage`: machine-readable manifest and
	// annotation coverage.
	if err := speccli.RegisterSpecCommand(root, "1.0"); err != nil {
		panic(err)
	}
	return root
}

// fitStatusProvider reports fit's effective runtime configuration for
// `fit status`. Priority 1000+ keeps it after kit's own sections.
func fitStatusProvider(_ context.Context) (cli.StatusSection, error) {
	cfg := Config()
	busPath := cfg.BusPath
	if cfg.Bus == "sqlite" && busPath == "" {
		busPath = defaultBusPath()
	}
	return cli.StatusSection{
		Title:    "fit",
		Status:   cli.StatusOK,
		Priority: 1000,
		Data: map[string]any{
			"version":    "0.1.0",
			"addr":       cfg.Addr,
			"model":      cfg.Model,
			"timeout_ms": cfg.Timeout,
			"traces_dir": cfg.TracesDir,
			"bus":        cfg.Bus,
			"bus_path":   busPath,
		},
	}, nil
}

// initBus creates the event bus from config and flags.
func initBus(cmd *cobra.Command) (bus.Bus, error) {
	cfg := Config()
	adapter := cfg.Bus

	pf := cmd.Root().PersistentFlags()
	if pf.Changed("bus") {
		adapter, _ = pf.GetString("bus")
	}

	switch adapter {
	case "sqlite":
		path := cfg.BusPath
		if pf.Changed("bus-path") {
			path, _ = pf.GetString("bus-path")
		}
		if path == "" {
			path = defaultBusPath()
		}
		return newSQLiteBus(path)
	case "memory", "":
		return bus.New(), nil
	default:
		return nil, fmt.Errorf("unknown bus adapter %q (want memory or sqlite)", adapter)
	}
}

// newSQLiteBus creates a bus backed by SQLiteAdapter, ensuring the
// parent directory exists.
func newSQLiteBus(path string) (bus.Bus, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("creating bus dir: %w", err)
	}
	sa, err := sqlitebus.NewAdapter(path)
	if err != nil {
		return nil, fmt.Errorf("sqlite bus at %s: %w", path, err)
	}
	return bus.New(bus.WithAdapter(sa)), nil
}

// defaultBusPath returns ~/.local/share/fit/events.db via XDG.
func defaultBusPath() string {
	dir, err := xdg.DataDir("fit")
	if err != nil || dir == "" {
		home, homeErr := os.UserHomeDir()
		if homeErr == nil && home != "" {
			dir = filepath.Join(home, ".local", "share", "fit")
		} else {
			dir = filepath.Join(os.TempDir(), "fit")
		}
	}
	return filepath.Join(dir, "events.db")
}
