//go:build !windows

package main

import "fmt"

func protectCheckpointBytes([]byte) ([]byte, error) {
	return nil, fmt.Errorf("protected checkpoint provider not configured for this OS")
}
func unprotectCheckpointBytes([]byte) ([]byte, error) {
	return nil, fmt.Errorf("protected checkpoint provider not configured for this OS")
}
func checkpointLease(string) (func(), error) { return func() {}, nil }
