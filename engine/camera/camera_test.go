package camera_test

import (
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/camera"
	camera_mocks "github.com/Carmen-Shannon/oxy-go/engine/camera/mocks"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

func TestRunCameraTests(t *testing.T) {
	suite.Run(t, new(cameraTest))
}

type cameraTest struct {
	suite.Suite
	controllerMock *camera_mocks.MockCameraController
	camera         camera.Camera
}

func (suite *cameraTest) SetupSubTest() {
	suite.controllerMock = camera_mocks.NewMockCameraController(suite.T())
	suite.controllerMock.EXPECT().Position().Return(float32(0), float32(0), float32(0)).Maybe()
	suite.controllerMock.EXPECT().Target().Return(float32(0), float32(0), float32(-1)).Maybe()
	suite.camera = camera.NewCamera(
		camera.WithController(suite.controllerMock),
	)
}

func (suite *cameraTest) TestNewCamera() {
	suite.Run("should create a new camera with provided options", func() {
		dummyCamera := camera.NewCamera(
			camera.WithUp(0, 1, 0),
			camera.WithFov(float32(45.0*(math.Pi/180.0))),
			camera.WithAspect(16.0/9.0),
			camera.WithNear(0.1),
			camera.WithFar(100.0),
			camera.WithController(suite.controllerMock),
			camera.WithBindGroupProvider(bind_group_provider.NewBindGroupProvider("test")),
		)
		suite.NotNil(dummyCamera)
	})
}

func (suite *cameraTest) TestUp() {
	suite.Run("should return the camera up vector", func() {
		x, y, z := suite.camera.Up()
		suite.Equal(float32(0), x)
		suite.Equal(float32(1), y)
		suite.Equal(float32(0), z)
	})
}

func (suite *cameraTest) TestFov() {
	suite.Run("should return the camera field of view", func() {
		fov := suite.camera.Fov()
		suite.Equal(float32(45.0*(math.Pi/180.0)), fov)
	})
}

func (suite *cameraTest) TestAspect() {
	suite.Run("should return the camera aspect ratio", func() {
		aspect := suite.camera.Aspect()
		suite.Equal(float32(1.0), aspect)
	})
}

func (suite *cameraTest) TestNear() {
	suite.Run("should return the camera near plane distance", func() {
		near := suite.camera.Near()
		suite.Equal(float32(0.1), near)
	})
}

func (suite *cameraTest) TestFar() {
	suite.Run("should return the camera far plane distance", func() {
		far := suite.camera.Far()
		suite.Equal(float32(100.0), far)
	})
}

func (suite *cameraTest) TestViewMatrix() {
	suite.Run("should return the camera view matrix", func() {
		m := suite.camera.ViewMatrix()
		suite.Equal(16, len(m))
	})
}

func (suite *cameraTest) TestProjectionMatrix() {
	suite.Run("should return the camera projection matrix", func() {
		m := suite.camera.ProjectionMatrix()
		suite.Equal(16, len(m))
	})
}

func (suite *cameraTest) TestViewProjectionMatrix() {
	suite.Run("should return the combined view-projection matrix", func() {
		m := suite.camera.ViewProjectionMatrix()
		suite.Equal(16, len(m))
	})
}

func (suite *cameraTest) TestInverseProjectionMatrix() {
	suite.Run("should return the inverse projection matrix", func() {
		m := suite.camera.InverseProjectionMatrix()
		suite.Equal(16, len(m))
	})
}

func (suite *cameraTest) TestPrevViewProjectionMatrix() {
	suite.Run("should return the prior view projection matrix after an update", func() {
		position := [3]float32{0, 0, 0}
		target := [3]float32{0, 0, -1}

		controllerMock := camera_mocks.NewMockCameraController(suite.T())
		controllerMock.EXPECT().Position().RunAndReturn(func() (float32, float32, float32) {
			return position[0], position[1], position[2]
		}).Twice()
		controllerMock.EXPECT().Target().RunAndReturn(func() (float32, float32, float32) {
			return target[0], target[1], target[2]
		}).Twice()

		cam := camera.NewCamera(camera.WithController(controllerMock))
		firstViewProjection := cam.ViewProjectionMatrix()

		target = [3]float32{1, 0, -1}
		cam.Update()

		suite.Equal(firstViewProjection, cam.PrevViewProjectionMatrix())
	})
}

func (suite *cameraTest) TestSetJitter() {
	suite.Run("should apply jitter to projection translation terms on update", func() {
		controllerMock := camera_mocks.NewMockCameraController(suite.T())
		controllerMock.EXPECT().Position().Return(float32(0), float32(0), float32(0)).Twice()
		controllerMock.EXPECT().Target().Return(float32(0), float32(0), float32(-1)).Twice()

		cam := camera.NewCamera(camera.WithController(controllerMock))
		baselineProjection := cam.ProjectionMatrix()

		cam.SetJitter(0.25, -0.5)
		cam.Update()

		jitteredProjection := cam.ProjectionMatrix()
		suite.InDelta(float64(baselineProjection[8])+0.25, float64(jitteredProjection[8]), 1e-6)
		suite.InDelta(float64(baselineProjection[9])-0.5, float64(jitteredProjection[9]), 1e-6)
	})
}

func (suite *cameraTest) TestController() {
	suite.Run("should return the attached controller", func() {
		ctrl := suite.camera.Controller()
		suite.Equal(suite.controllerMock, ctrl)
	})
}

func (suite *cameraTest) TestBindGroupProvider() {
	suite.Run("should return a non-nil bind group provider", func() {
		bgp := suite.camera.BindGroupProvider()
		suite.NotNil(bgp)
	})
}

func (suite *cameraTest) TestUpdate() {
	suite.Run("should recompute matrices when a controller is attached", func() {
		suite.camera.Update()
	})

	suite.Run("should be a no-op when no controller is attached", func() {
		c := camera.NewCamera()
		c.Update()
	})
}

func (suite *cameraTest) TestSetUp() {
	suite.Run("should update the camera up vector", func() {
		suite.camera.SetUp(0, 0, 1)
		x, y, z := suite.camera.Up()
		suite.Equal(float32(0), x)
		suite.Equal(float32(0), y)
		suite.Equal(float32(1), z)
	})
}

func (suite *cameraTest) TestSetFov() {
	suite.Run("should update the camera field of view", func() {
		suite.camera.SetFov(float32(90.0 * (math.Pi / 180.0)))
		suite.Equal(float32(90.0*(math.Pi/180.0)), suite.camera.Fov())
	})
}

func (suite *cameraTest) TestSetAspect() {
	suite.Run("should update the camera aspect ratio", func() {
		suite.camera.SetAspect(4.0 / 3.0)
		suite.Equal(float32(4.0/3.0), suite.camera.Aspect())
	})
}

func (suite *cameraTest) TestSetNear() {
	suite.Run("should update the camera near plane distance", func() {
		suite.camera.SetNear(0.5)
		suite.Equal(float32(0.5), suite.camera.Near())
	})
}

func (suite *cameraTest) TestSetFar() {
	suite.Run("should update the camera far plane distance", func() {
		suite.camera.SetFar(500.0)
		suite.Equal(float32(500.0), suite.camera.Far())
	})
}

func (suite *cameraTest) TestSetController() {
	suite.Run("should update the attached controller", func() {
		newMock := camera_mocks.NewMockCameraController(suite.T())
		suite.camera.SetController(newMock)
		suite.Equal(newMock, suite.camera.Controller())
	})
}

func (suite *cameraTest) TestSetBindGroupProvider() {
	suite.Run("should update the bind group provider", func() {
		newBGP := bind_group_provider.NewBindGroupProvider("new-test")
		suite.camera.SetBindGroupProvider(newBGP)
		suite.Equal(newBGP, suite.camera.BindGroupProvider())
	})
}

func (suite *cameraTest) TestSnapshot() {
	suite.Run("includes perspective settings and controller parameters", func() {
		ctrl := camera_mocks.NewMockCameraController(suite.T())
		ctrl.EXPECT().Position().Return(float32(1), float32(2), float32(3)).Maybe()
		ctrl.EXPECT().Target().Return(float32(4), float32(5), float32(6)).Maybe()
		ctrl.EXPECT().Radius().Return(float32(7)).Maybe()
		ctrl.EXPECT().Azimuth().Return(float32(0.5)).Maybe()
		ctrl.EXPECT().Elevation().Return(float32(0.25)).Maybe()
		ctrl.EXPECT().MinRadius().Return(float32(1)).Maybe()
		ctrl.EXPECT().MaxRadius().Return(float32(100)).Maybe()
		ctrl.EXPECT().MinElevation().Return(float32(-0.9)).Maybe()
		ctrl.EXPECT().MaxElevation().Return(float32(1.5)).Maybe()
		ctrl.EXPECT().OrbitSpeed().Return(float32(2)).Maybe()
		ctrl.EXPECT().MouseSensitivity().Return(float32(0.1)).Maybe()
		ctrl.EXPECT().ZoomSpeed().Return(float32(0.2)).Maybe()
		ctrl.EXPECT().PanSpeed().Return(float32(0.3)).Maybe()

		c := camera.NewCamera(
			camera.WithUp(0, 1, 0),
			camera.WithFov(float32(math.Pi/3)),
			camera.WithAspect(1.777),
			camera.WithNear(0.05),
			camera.WithFar(500),
			camera.WithController(ctrl),
		)

		snap := c.Snapshot()
		suite.Equal([3]float32{0, 1, 0}, snap["up"])
		suite.InDelta(float32(math.Pi/3), snap["fov"].(float32), 1e-6)
		suite.InDelta(float32(1.777), snap["aspect"].(float32), 1e-6)
		suite.InDelta(float32(0.05), snap["near"].(float32), 1e-6)
		suite.InDelta(float32(500), snap["far"].(float32), 1e-6)
		suite.Equal([3]float32{1, 2, 3}, snap["position"])
		suite.Equal([3]float32{4, 5, 6}, snap["target"])

		controller := snap["controller"].(map[string]any)
		suite.InDelta(float32(7), controller["radius"].(float32), 1e-6)
		suite.InDelta(float32(0.5), controller["azimuth"].(float32), 1e-6)
		suite.InDelta(float32(0.25), controller["elevation"].(float32), 1e-6)
		suite.Equal([3]float32{4, 5, 6}, controller["target"])
		suite.InDelta(float32(1), controller["minRadius"].(float32), 1e-6)
		suite.InDelta(float32(100), controller["maxRadius"].(float32), 1e-6)
		suite.InDelta(float32(-0.9), controller["minElevation"].(float32), 1e-6)
		suite.InDelta(float32(1.5), controller["maxElevation"].(float32), 1e-6)
		suite.InDelta(float32(2), controller["orbitSpeed"].(float32), 1e-6)
		suite.InDelta(float32(0.1), controller["mouseSensitivity"].(float32), 1e-6)
		suite.InDelta(float32(0.2), controller["zoomSpeed"].(float32), 1e-6)
		suite.InDelta(float32(0.3), controller["panSpeed"].(float32), 1e-6)
	})

	suite.Run("omits controller when none is attached", func() {
		c := camera.NewCamera()
		snap := c.Snapshot()
		suite.NotContains(snap, "controller")
		suite.Equal([3]float32{}, snap["position"])
		suite.Equal([3]float32{}, snap["target"])
	})
}
