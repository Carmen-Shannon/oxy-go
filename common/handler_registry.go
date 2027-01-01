package common

import "sync"

// HandlerEntry is a registered handler callback with pointer identity for
// removal from a [HandlerRegistry].
type HandlerEntry[T any] struct {
	fn T
}

// HandlerRegistry is a concurrency-safe registry of handler callbacks that can
// be removed by entry identity. The zero value is ready to use.
type HandlerRegistry[T any] struct {
	mu      sync.RWMutex
	entries []*HandlerEntry[T]
}

// Add appends fn to the registry in registration order and returns its entry.
//
// Parameters:
//   - fn: the handler callback to register
//
// Returns:
//   - *HandlerEntry[T]: the registered handler entry used for removal
func (r *HandlerRegistry[T]) Add(fn T) *HandlerEntry[T] {
	r.mu.Lock()
	defer r.mu.Unlock()

	entry := &HandlerEntry[T]{fn: fn}
	r.entries = append(r.entries, entry)
	return entry
}

// Remove deletes entry from the registry by pointer identity.
//
// Parameters:
//   - entry: the handler entry to remove
//
// Returns:
//   - bool: true when the entry was found and removed
//   - bool: true when the removal left the registry empty
func (r *HandlerRegistry[T]) Remove(entry *HandlerEntry[T]) (removed, empty bool) {
	r.mu.Lock()
	defer r.mu.Unlock()

	for i, h := range r.entries {
		if h == entry {
			r.entries = append(r.entries[:i], r.entries[i+1:]...)
			return true, len(r.entries) == 0
		}
	}
	return false, false
}

// Len returns the number of registered handler callbacks.
//
// Returns:
//   - int: the number of registered handler callbacks
func (r *HandlerRegistry[T]) Len() int {
	r.mu.RLock()
	defer r.mu.RUnlock()

	return len(r.entries)
}

// Snapshot returns a copy of the registered handler callbacks in registration
// order. The returned slice may be invoked without holding the registry lock.
//
// Returns:
//   - []T: a copy of the registered handler callbacks
func (r *HandlerRegistry[T]) Snapshot() []T {
	r.mu.RLock()
	defer r.mu.RUnlock()

	fns := make([]T, 0, len(r.entries))
	for _, entry := range r.entries {
		fns = append(fns, entry.fn)
	}
	return fns
}

// Subscribe registers fn and returns an idempotent unsubscribe closure. The
// closure removes fn by pointer identity without holding the registry lock
// during handler invocation.
//
// Parameters:
//   - fn: the handler callback to register
//
// Returns:
//   - func(): idempotent cleanup closure that unregisters fn exactly once
func (r *HandlerRegistry[T]) Subscribe(fn T) func() {
	entry := r.Add(fn)
	var once sync.Once
	return func() {
		once.Do(func() {
			r.Remove(entry)
		})
	}
}
