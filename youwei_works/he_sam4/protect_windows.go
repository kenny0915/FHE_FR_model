//go:build windows

package main

import (
	"fmt"
	"golang.org/x/sys/windows"
	"runtime"
	"unsafe"
)

func protectCheckpointBytes(raw []byte) ([]byte, error) {
	if len(raw) == 0 {
		return nil, fmt.Errorf("empty protected payload")
	}
	in := windows.DataBlob{Size: uint32(len(raw)), Data: &raw[0]}
	var out windows.DataBlob
	if e := windows.CryptProtectData(&in, nil, nil, 0, nil, windows.CRYPTPROTECT_UI_FORBIDDEN, &out); e != nil {
		return nil, e
	}
	defer windows.LocalFree(windows.Handle(uintptr(unsafe.Pointer(out.Data))))
	b := append([]byte(nil), unsafe.Slice(out.Data, int(out.Size))...)
	runtime.KeepAlive(raw)
	return b, nil
}
func unprotectCheckpointBytes(sealed []byte) ([]byte, error) {
	if len(sealed) == 0 {
		return nil, fmt.Errorf("empty protected checkpoint")
	}
	in := windows.DataBlob{Size: uint32(len(sealed)), Data: &sealed[0]}
	var out windows.DataBlob
	if e := windows.CryptUnprotectData(&in, nil, nil, 0, nil, windows.CRYPTPROTECT_UI_FORBIDDEN, &out); e != nil {
		return nil, e
	}
	defer windows.LocalFree(windows.Handle(uintptr(unsafe.Pointer(out.Data))))
	b := append([]byte(nil), unsafe.Slice(out.Data, int(out.Size))...)
	wipe(unsafe.Slice(out.Data, int(out.Size)))
	runtime.KeepAlive(sealed)
	return b, nil
}

func checkpointLease(id string) (func(), error) {
	runtime.LockOSThread()
	name, e := windows.UTF16PtrFromString("Local\\FHEFullModel_" + id)
	if e != nil {
		runtime.UnlockOSThread()
		return nil, e
	}
	h, e := windows.CreateMutex(nil, false, name)
	if e != nil && h == 0 {
		runtime.UnlockOSThread()
		return nil, e
	}
	state, e := windows.WaitForSingleObject(h, 0)
	if e != nil || (state != windows.WAIT_OBJECT_0 && state != windows.WAIT_ABANDONED) {
		windows.CloseHandle(h)
		runtime.UnlockOSThread()
		return nil, fmt.Errorf("another inference process owns this output directory")
	}
	return func() { windows.ReleaseMutex(h); windows.CloseHandle(h); runtime.UnlockOSThread() }, nil
}
