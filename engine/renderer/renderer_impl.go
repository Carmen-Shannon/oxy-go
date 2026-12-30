package renderer

import (
	"sync"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipeline"
)

// renderer is the implementation of the Renderer interface.
type renderer struct {
	common.DelegateImpl[Renderer]

	mu *sync.Mutex

	pipelineCache map[string]pipeline.Pipeline

	backendType RendererBackendType
	backend     RendererBackend

	// presentMode is the resolved surface present mode for the renderer.
	presentMode PresentMode

	// msaa is the resolved multisample anti-aliasing sample count.
	msaa MSAASampleCount

	// Pre-creation config collected from builder options
	forceFallbackAdapter   bool
	pendingPresentMode     *PresentMode
	pendingMSAA            *MSAASampleCount
	injections             map[string]string
	gpuSerializedProfiling bool
}

func (r *renderer) Snapshot() map[string]any {
	injections := make(map[string]string, len(r.injections))
	for k, v := range r.injections {
		injections[k] = v
	}

	return map[string]any{
		"backend":                backendTypeString(r.backendType),
		"presentMode":            presentModeString(r.presentMode),
		"msaaSampleCount":        uint32(r.msaa),
		"forceSoftwareRenderer":  r.forceFallbackAdapter,
		"gpuSerializedProfiling": r.gpuSerializedProfiling,
		"shaderInjections":       injections,
	}
}

// presentModeString returns the stable string name for a PresentMode.
//
// Parameters:
//   - mode: the present mode to name
//
// Returns:
//   - string: the stable name ("vsync", "uncapped", "mailbox", or "unknown")
func presentModeString(mode PresentMode) string {
	switch mode {
	case PresentModeVSync:
		return "vsync"
	case PresentModeUncapped:
		return "uncapped"
	case PresentModeMailbox:
		return "mailbox"
	default:
		return "unknown"
	}
}

// backendTypeString returns the stable string name for a RendererBackendType.
//
// Parameters:
//   - t: the backend type to name
//
// Returns:
//   - string: the stable name ("wgpu", or "unknown")
func backendTypeString(t RendererBackendType) string {
	switch t {
	case BackendTypeWGPU:
		return "wgpu"
	default:
		return "unknown"
	}
}
