package scene_test

import (
	"os"
	"testing"

	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/suite"

	camera_mocks "github.com/Carmen-Shannon/oxy-go/engine/camera/mocks"
	"github.com/Carmen-Shannon/oxy-go/engine/collision"
	collision_mocks "github.com/Carmen-Shannon/oxy-go/engine/collision/mocks"
	game_object_mocks "github.com/Carmen-Shannon/oxy-go/engine/game_object/mocks"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/physics"
	"github.com/Carmen-Shannon/oxy-go/engine/physics/fluid"
	renderer_mocks "github.com/Carmen-Shannon/oxy-go/engine/renderer/mocks"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/taa"
	"github.com/Carmen-Shannon/oxy-go/engine/scene"
)

func TestRunSceneTests(t *testing.T) {
	suite.Run(t, new(sceneTest))
}

type sceneTest struct {
	suite.Suite
	cameraMock   *camera_mocks.MockCamera
	rendererMock *renderer_mocks.MockRenderer
	scene        scene.Scene
}

func (suite *sceneTest) SetupSuite() {
	for {
		if _, err := os.Stat("go.mod"); err == nil {
			break
		}
		if err := os.Chdir(".."); err != nil {
			suite.T().Fatalf("failed to locate module root: %v", err)
		}
	}
}

func (suite *sceneTest) SetupSubTest() {
	suite.cameraMock = camera_mocks.NewMockCamera(suite.T())
	suite.cameraMock.EXPECT().BindGroupProvider().Return(nil).Maybe()
	suite.rendererMock = renderer_mocks.NewMockRenderer(suite.T())
	suite.rendererMock.EXPECT().SetInjections(mock.Anything).Return().Maybe()
	suite.rendererMock.EXPECT().CreateHiZTextures(mock.Anything, mock.Anything).Return(nil, nil, nil, nil, 0).Maybe()
	suite.scene = scene.NewScene("test", suite.cameraMock, suite.rendererMock)
}

func (suite *sceneTest) TestNewScene() {
	suite.Run("panics when camera is nil", func() {
		suite.Panics(func() {
			scene.NewScene("test", nil, suite.rendererMock)
		})
	})

	suite.Run("panics when renderer is nil", func() {
		suite.Panics(func() {
			scene.NewScene("test", suite.cameraMock, nil)
		})
	})

	suite.Run("creates scene with valid args", func() {
		suite.NotNil(suite.scene)
	})

	suite.Run("scene name is set from constructor arg", func() {
		suite.Equal("test", suite.scene.Name())
	})

	suite.Run("creates scene without panic when hiz fallback fails", func() {
		cam := camera_mocks.NewMockCamera(suite.T())
		cam.EXPECT().BindGroupProvider().Return(nil).Maybe()
		r := renderer_mocks.NewMockRenderer(suite.T())
		r.EXPECT().SetInjections(mock.Anything).Return().Maybe()
		r.EXPECT().CreateHiZTextures(1, 1).Return(nil, nil, nil, nil, 0).Once()
		var s scene.Scene
		suite.NotPanics(func() {
			s = scene.NewScene("hiz-fail", cam, r)
		})
		suite.NotNil(s)
	})
}

func (suite *sceneTest) TestName() {
	suite.Run("returns name set at construction", func() {
		suite.Equal("test", suite.scene.Name())
	})
}

func (suite *sceneTest) TestSetName() {
	suite.Run("updates the scene name", func() {
		suite.scene.SetName("renamed")
		suite.Equal("renamed", suite.scene.Name())
	})
}

func (suite *sceneTest) TestLifecycle() {
	suite.Run("default lifecycle is non-nil and registered", func() {
		lc := suite.scene.Lifecycle()
		suite.NotNil(lc)
		suite.Equal(lifecycle.LifecycleStateRegistered, lc.State())
	})
}

func (suite *sceneTest) TestCamera() {
	suite.Run("returns the camera provided at construction", func() {
		suite.Equal(suite.cameraMock, suite.scene.Camera())
	})
}

func (suite *sceneTest) TestSetCamera() {
	suite.Run("replaces the camera", func() {
		newCam := camera_mocks.NewMockCamera(suite.T())
		suite.scene.SetCamera(newCam)
		suite.Equal(newCam, suite.scene.Camera())
	})
}

func (suite *sceneTest) TestRenderer() {
	suite.Run("returns the renderer provided at construction", func() {
		suite.Equal(suite.rendererMock, suite.scene.Renderer())
	})
}

func (suite *sceneTest) TestSetRenderer() {
	suite.Run("replaces the renderer", func() {
		newR := renderer_mocks.NewMockRenderer(suite.T())
		suite.scene.SetRenderer(newR)
		suite.Equal(newR, suite.scene.Renderer())
	})
}

func (suite *sceneTest) TestSetPhysicsHandler() {
	suite.Run("does not panic when setting a physics handler", func() {
		suite.NotPanics(func() {
			ph := physics.NewPhysics()
			suite.scene.SetPhysicsHandler(ph)
		})
	})
}

func (suite *sceneTest) TestCullingDisabled() {
	suite.Run("default is false", func() {
		suite.False(suite.scene.CullingDisabled())
	})

	suite.Run("WithCullingDisabled true sets initial state to true", func() {
		cam := camera_mocks.NewMockCamera(suite.T())
		cam.EXPECT().BindGroupProvider().Return(nil).Maybe()
		r := renderer_mocks.NewMockRenderer(suite.T())
		r.EXPECT().SetInjections(mock.Anything).Return().Maybe()
		r.EXPECT().CreateHiZTextures(mock.Anything, mock.Anything).Return(nil, nil, nil, nil, 0).Maybe()
		s := scene.NewScene("cull-test", cam, r, scene.WithCullingDisabled(true))
		suite.True(s.CullingDisabled())
	})
}

func (suite *sceneTest) TestSetCullingDisabled() {
	suite.Run("can enable culling disabled", func() {
		suite.scene.SetCullingDisabled(true)
		suite.True(suite.scene.CullingDisabled())
	})

	suite.Run("can re-enable culling", func() {
		suite.scene.SetCullingDisabled(true)
		suite.scene.SetCullingDisabled(false)
		suite.False(suite.scene.CullingDisabled())
	})
}

func (suite *sceneTest) TestCount() {
	suite.Run("returns zero for empty scene", func() {
		suite.Equal(0, suite.scene.Count())
	})
}

func (suite *sceneTest) TestCountEphemeral() {
	suite.Run("returns zero for empty scene", func() {
		suite.Equal(0, suite.scene.CountEphemeral())
	})
}

func (suite *sceneTest) TestGet() {
	suite.Run("returns nil for non-existent id", func() {
		suite.Nil(suite.scene.Get(9999))
	})
}

func (suite *sceneTest) TestRemove() {
	suite.Run("no-ops without panicking for non-existent id", func() {
		suite.NotPanics(func() {
			suite.scene.RemoveGameObject(9999)
		})
	})
}

func (suite *sceneTest) TestAmbientColor() {
	suite.Run("default ambient color is zero", func() {
		c := suite.scene.AmbientColor()
		suite.Equal([3]float32{0, 0, 0}, c)
	})
}

func (suite *sceneTest) TestSetAmbientColor() {
	suite.Run("round-trips the ambient color through the light handler", func() {
		color := [3]float32{0.1, 0.2, 0.3}
		suite.scene.SetAmbientColor(color)
		suite.Equal(color, suite.scene.AmbientColor())
	})
}

func (suite *sceneTest) TestLights() {
	suite.Run("returns empty slice for uninitialized scene", func() {
		lights := suite.scene.Lights()
		suite.Empty(lights)
	})
}

func (suite *sceneTest) TestRemoveLight() {
	suite.Run("does not panic when no lights are present", func() {
		suite.NotPanics(func() {
			suite.scene.RemoveLight(nil)
		})
	})
}

func (suite *sceneTest) TestDetachLight() {
	suite.Run("no-op when game object light is nil", func() {
		obj := game_object_mocks.NewMockGameObject(suite.T())
		obj.EXPECT().Light().Return(nil)
		suite.NotPanics(func() {
			suite.scene.DetachLight(obj)
		})
	})
}

func (suite *sceneTest) TestResize() {
	suite.Run("calls renderer Resize with provided dimensions", func() {
		suite.rendererMock.EXPECT().Resize(800, 600).Return().Once()
		suite.cameraMock.EXPECT().SetAspect(float32(800) / float32(600)).Return().Once()
		suite.scene.Resize(800, 600)
	})

	suite.Run("does not call SetAspect when height is zero", func() {
		suite.rendererMock.EXPECT().Resize(800, 0).Return().Once()
		suite.scene.Resize(800, 0)
	})

	suite.Run("resizes the taa handler when taa is enabled", func() {
		cam := camera_mocks.NewMockCamera(suite.T())
		cam.EXPECT().BindGroupProvider().Return(nil).Maybe()
		r := renderer_mocks.NewMockRenderer(suite.T())
		r.EXPECT().SetInjections(mock.Anything).Return().Maybe()
		r.EXPECT().CreateHiZTextures(mock.Anything, mock.Anything).Return(nil, nil, nil, nil, 0).Maybe()
		handler := taa.NewHandler(taa.WithTAAScreenSize(640, 480))
		handler.SetEnabled(true)
		s := scene.NewScene("taa-resize", cam, r, scene.WithTAAHandler(handler))
		r.EXPECT().Resize(1024, 768).Return().Once()
		cam.EXPECT().SetAspect(float32(1024) / float32(768)).Return().Once()
		s.Resize(1024, 768)
		suite.Equal(1024, handler.ScreenWidth())
		suite.Equal(768, handler.ScreenHeight())
	})
}

func (suite *sceneTest) TestDrawCalls() {
	suite.Run("returns nil for empty animator pool", func() {
		err := suite.scene.DrawCalls()
		suite.NoError(err)
	})
}

func (suite *sceneTest) TestPrepareCompute() {
	suite.Run("completes without panic for empty scene with nil bgp", func() {
		suite.cameraMock.EXPECT().Update().Return().Once()
		suite.cameraMock.EXPECT().ViewProjectionMatrix().Return([16]float32{}).Once()
		suite.cameraMock.EXPECT().ProjectionMatrix().Return([16]float32{}).Once()
		suite.NotPanics(func() {
			suite.scene.PrepareCompute(0.016)
		})
	})
}

func (suite *sceneTest) TestPrepareComputeCollisionHandler() {
	suite.Run("invokes the handler prepare with nil physics", func() {
		cam := camera_mocks.NewMockCamera(suite.T())
		cam.EXPECT().BindGroupProvider().Return(nil).Maybe()
		cam.EXPECT().Update().Return().Once()
		cam.EXPECT().ViewProjectionMatrix().Return([16]float32{}).Once()
		cam.EXPECT().ProjectionMatrix().Return([16]float32{}).Once()
		r := renderer_mocks.NewMockRenderer(suite.T())
		r.EXPECT().SetInjections(mock.Anything).Return().Maybe()
		r.EXPECT().CreateHiZTextures(mock.Anything, mock.Anything).Return(nil, nil, nil, nil, 0).Maybe()
		handler := collision_mocks.NewMockCollision(suite.T())
		handler.EXPECT().Prepare(mock.Anything, mock.Anything).Return().Once()
		s := scene.NewScene("collision-prepare-test", cam, r, scene.WithCollisionHandler(handler))
		suite.NotPanics(func() {
			s.PrepareCompute(0.016)
		})
	})
}

func (suite *sceneTest) TestPrepareShadows() {
	suite.Run("no-ops without panic when lighting not enabled", func() {
		suite.NotPanics(func() {
			suite.scene.PrepareShadows()
		})
	})
}

func (suite *sceneTest) TestPrepareLightCulling() {
	suite.Run("no-ops without panic when lighting not enabled", func() {
		suite.NotPanics(func() {
			suite.scene.PrepareLightCulling()
		})
	})
}

func (suite *sceneTest) TestPrepareGBuffer() {
	suite.Run("no-ops without panic when gbuffer not enabled", func() {
		suite.NotPanics(func() {
			suite.scene.PrepareGBuffer()
		})
	})
}

func (suite *sceneTest) TestPrepareSSAO() {
	suite.Run("no-ops without panic when ssao not enabled", func() {
		suite.NotPanics(func() {
			suite.scene.PrepareSSAO()
		})
	})
}

func (suite *sceneTest) TestPrepareContactShadows() {
	suite.Run("no-ops without panic when contact shadows not enabled", func() {
		suite.NotPanics(func() {
			suite.scene.PrepareContactShadows()
		})
	})
}

func (suite *sceneTest) TestPrepareSSR() {
	suite.Run("no-ops without panic when ssr not enabled", func() {
		suite.NotPanics(func() {
			suite.scene.PrepareSSR()
		})
	})
}

func (suite *sceneTest) TestPrepareComposition() {
	suite.Run("no-ops without panic when composition not enabled", func() {
		suite.NotPanics(func() {
			suite.scene.PrepareComposition()
		})
	})
}

func (suite *sceneTest) TestBeginHDRFrame() {
	suite.Run("does not panic when composition not initialized", func() {
		suite.NotPanics(func() {
			suite.scene.BeginHDRFrame()
		})
	})
}

func (suite *sceneTest) TestPrepareTAA() {
	suite.Run("no-ops without panic when taa not enabled", func() {
		suite.NotPanics(func() {
			suite.scene.PrepareTAA()
		})
	})
}

func (suite *sceneTest) TestWithTAAHandler() {
	suite.Run("does not panic when setting a custom taa handler", func() {
		cam := camera_mocks.NewMockCamera(suite.T())
		cam.EXPECT().BindGroupProvider().Return(nil).Maybe()
		r := renderer_mocks.NewMockRenderer(suite.T())
		r.EXPECT().SetInjections(mock.Anything).Return().Maybe()
		r.EXPECT().CreateHiZTextures(mock.Anything, mock.Anything).Return(nil, nil, nil, nil, 0).Maybe()
		handler := taa.NewHandler(taa.WithTAAScreenSize(800, 600))
		s := scene.NewScene("taa-test", cam, r, scene.WithTAAHandler(handler))
		suite.NotNil(s)
	})
}

func (suite *sceneTest) TestFluidHandler() {
	suite.Run("default fluid handler is nil", func() {
		suite.Nil(suite.scene.FluidHandler())
	})
}

func (suite *sceneTest) TestWithFluidHandler() {
	suite.Run("attaches the handler to the scene", func() {
		cam := camera_mocks.NewMockCamera(suite.T())
		cam.EXPECT().BindGroupProvider().Return(nil).Maybe()
		r := renderer_mocks.NewMockRenderer(suite.T())
		r.EXPECT().SetInjections(mock.Anything).Return().Maybe()
		r.EXPECT().CreateHiZTextures(mock.Anything, mock.Anything).Return(nil, nil, nil, nil, 0).Maybe()
		fl := fluid.NewFluid()
		s := scene.NewScene("fluid-test", cam, r, scene.WithFluidHandler(fl))
		suite.Equal(fl, s.FluidHandler())
	})

	suite.Run("nil handler leaves the handler nil", func() {
		cam := camera_mocks.NewMockCamera(suite.T())
		cam.EXPECT().BindGroupProvider().Return(nil).Maybe()
		r := renderer_mocks.NewMockRenderer(suite.T())
		r.EXPECT().SetInjections(mock.Anything).Return().Maybe()
		r.EXPECT().CreateHiZTextures(mock.Anything, mock.Anything).Return(nil, nil, nil, nil, 0).Maybe()
		s := scene.NewScene("fluid-nil-test", cam, r, scene.WithFluidHandler(nil))
		suite.Nil(s.FluidHandler())
	})
}

func (suite *sceneTest) TestWithCollisionHandler() {
	suite.Run("attaches the handler to the scene", func() {
		cam := camera_mocks.NewMockCamera(suite.T())
		cam.EXPECT().BindGroupProvider().Return(nil).Maybe()
		r := renderer_mocks.NewMockRenderer(suite.T())
		r.EXPECT().SetInjections(mock.Anything).Return().Maybe()
		r.EXPECT().CreateHiZTextures(mock.Anything, mock.Anything).Return(nil, nil, nil, nil, 0).Maybe()
		handler := collision.NewCollision()
		s := scene.NewScene("collision-test", cam, r, scene.WithCollisionHandler(handler))
		suite.Equal(handler, s.CollisionHandler())
	})

	suite.Run("default is nil when no option is given", func() {
		suite.Nil(suite.scene.CollisionHandler())
	})

	suite.Run("nil handler leaves the handler nil", func() {
		cam := camera_mocks.NewMockCamera(suite.T())
		cam.EXPECT().BindGroupProvider().Return(nil).Maybe()
		r := renderer_mocks.NewMockRenderer(suite.T())
		r.EXPECT().SetInjections(mock.Anything).Return().Maybe()
		r.EXPECT().CreateHiZTextures(mock.Anything, mock.Anything).Return(nil, nil, nil, nil, 0).Maybe()
		s := scene.NewScene("collision-nil-test", cam, r, scene.WithCollisionHandler(nil))
		suite.Nil(s.CollisionHandler())
	})
}

func (suite *sceneTest) TestSetFluidHandler() {
	suite.Run("sets a non-nil handler", func() {
		fl := fluid.NewFluid()
		suite.scene.SetFluidHandler(fl)
		suite.Equal(fl, suite.scene.FluidHandler())
	})

	suite.Run("clears the handler with nil", func() {
		fl := fluid.NewFluid()
		suite.scene.SetFluidHandler(fl)
		suite.scene.SetFluidHandler(nil)
		suite.Nil(suite.scene.FluidHandler())
	})
}
