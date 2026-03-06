using DJI.WindowsSDK;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices.WindowsRuntime;
using System.Threading.Tasks;
using Windows.Foundation;
using Windows.Storage;
using Windows.UI.Core;
using Windows.UI.Xaml;
using Windows.UI.Xaml.Controls;
using Windows.UI.Xaml.Media.Imaging;
using Windows.UI.Xaml.Navigation;
using DJIVideoParser;
using System.ComponentModel.DataAnnotations;
using System.Runtime.InteropServices;

namespace DJIWindowsSDKSample.FPV
{
    public class Detection
    {
        public OpenCvSharp.Rect BoundingBox { get; set; }
        public float Confidence { get; set; }
        public int ClassId { get; set; }
        public string ClassName { get; set; }
    }

    public sealed partial class FPVPage : Page
    {
        private DJIVideoParser.Parser videoParser;
        private bool frontLEDsOn = false;
        private InferenceSession session;
        private WriteableBitmap writeableBmp;
        private readonly string[] classNames = new string[] { "Drowning", "Person out of water", "Swimming" };
        private readonly object processingLock = new object();
        private bool isProcessing = false;
        private Mat currentFrame;
        private LocationCoordinate2D? currentLocation;
        private System.DateTime? lastDrowningDetectionTime;
        private readonly System.TimeSpan drowningAlertCooldown = System.TimeSpan.FromSeconds(10);

        public FPVPage()
        {
            this.InitializeComponent();
            InitializeOnnxModel();
            SubscribeToLocationUpdates();
        }

        private void SubscribeToLocationUpdates()
        {
            var flightController = DJISDKManager.Instance.ComponentManager.GetFlightControllerHandler(0, 0);
            if (flightController != null)
            {
                flightController.AircraftLocationChanged += FlightController_AircraftLocationChanged;
            }
        }

        private void FlightController_AircraftLocationChanged(object sender, LocationCoordinate2D? value)
        {
            if (value.HasValue)
            {
                currentLocation = value;
                _ = Dispatcher.RunAsync(CoreDispatcherPriority.Normal, () =>
                {
                    LocationText.Text = $"当前位置:\n纬度: {value.Value.latitude:F6}\n经度: {value.Value.longitude:F6}";
                });
            }
        }

        private void ValidateModel()
        {
            if (session != null)
            {
                System.Diagnostics.Debug.WriteLine("\nModel Input Info:");
                foreach (var input in session.InputMetadata)
                {
                    System.Diagnostics.Debug.WriteLine($"Input: {input.Key}");
                    System.Diagnostics.Debug.WriteLine($"Shape: {string.Join(",", input.Value.Dimensions)}");
                    System.Diagnostics.Debug.WriteLine($"Type: {input.Value.ElementType}");
                }

                System.Diagnostics.Debug.WriteLine("\nModel Output Info:");
                foreach (var output in session.OutputMetadata)
                {
                    System.Diagnostics.Debug.WriteLine($"Output: {output.Key}");
                    System.Diagnostics.Debug.WriteLine($"Shape: {string.Join(",", output.Value.Dimensions)}");
                    System.Diagnostics.Debug.WriteLine($"Type: {output.Value.ElementType}");
                }
            }
        }

        private async void InitializeOnnxModel()
        {
            try
            {
                StorageFile modelFile = await StorageFile.GetFileFromApplicationUriAsync(new Uri("ms-appx:///Assets/yolov9s.onnx"));
                var modelBuffer = await FileIO.ReadBufferAsync(modelFile);
                byte[] modelArray = modelBuffer.ToArray();

                var sessionOptions = new SessionOptions();
                sessionOptions.EnableMemoryPattern = false;
                sessionOptions.EnableCpuMemArena = false;

                session = new InferenceSession(modelArray, sessionOptions);
                System.Diagnostics.Debug.WriteLine("ONNX model loaded successfully");
                ValidateModel();
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"Error loading ONNX model: {ex.Message}");
                System.Diagnostics.Debug.WriteLine(ex.StackTrace);
            }
        }

        protected override async void OnNavigatedTo(NavigationEventArgs e)
        {
            base.OnNavigatedTo(e);
            await InitializeVideoFeedModule();
            await DJISDKManager.Instance.ComponentManager.GetCameraHandler(0, 0)
                .SetCameraWorkModeAsync(new CameraWorkModeMsg { value = CameraWorkMode.SHOOT_PHOTO });
        }

        protected override void OnNavigatedFrom(NavigationEventArgs e)
        {
            base.OnNavigatedFrom(e);
            var flightController = DJISDKManager.Instance.ComponentManager.GetFlightControllerHandler(0, 0);
            if (flightController != null)
            {
                flightController.AircraftLocationChanged -= FlightController_AircraftLocationChanged;
            }
            UninitializeVideoFeedModule();
            DisposeResources();
        }

        private void DisposeResources()
        {
            if (currentFrame != null)
            {
                currentFrame.Dispose();
                currentFrame = null;
            }
            if (session != null)
            {
                session.Dispose();
                session = null;
            }
            writeableBmp = null;
        }

        private async Task InitializeVideoFeedModule()
        {
            await Dispatcher.RunAsync(CoreDispatcherPriority.Normal, async () =>
            {
                if (videoParser == null)
                {
                    videoParser = new DJIVideoParser.Parser();
                    videoParser.Initialize(delegate (byte[] data)
                    {
                        return DJISDKManager.Instance.VideoFeeder.ParseAssitantDecodingInfo(0, data);
                    });
                    videoParser.SetSurfaceAndVideoCallback(0, 0, swapChainPanel, ReceiveDecodedData);
                    DJISDKManager.Instance.VideoFeeder.GetPrimaryVideoFeed(0).VideoDataUpdated += OnVideoPush;
                }
                DJISDKManager.Instance.ComponentManager.GetCameraHandler(0, 0).CameraTypeChanged += OnCameraTypeChanged;
                var type = await DJISDKManager.Instance.ComponentManager.GetCameraHandler(0, 0).GetCameraTypeAsync();
                OnCameraTypeChanged(this, type.value);
            });
        }

        private void UninitializeVideoFeedModule()
        {
            if (DJISDKManager.Instance.SDKRegistrationResultCode == SDKError.NO_ERROR)
            {
                videoParser.SetSurfaceAndVideoCallback(0, 0, null, null);
                DJISDKManager.Instance.VideoFeeder.GetPrimaryVideoFeed(0).VideoDataUpdated -= OnVideoPush;
                DJISDKManager.Instance.ComponentManager.GetCameraHandler(0, 0).CameraTypeChanged -= OnCameraTypeChanged;
            }
        }

        private void OnVideoPush(VideoFeed sender, byte[] bytes)
        {
            videoParser.PushVideoData(0, 0, bytes, bytes.Length);
        }

        private float[] PreprocessImage(Mat frame)
        {
            using (Mat resized = new Mat())
            {
                Cv2.Resize(frame, resized, new OpenCvSharp.Size(640, 640));

                using (Mat bgr = new Mat())
                {
                    Cv2.CvtColor(resized, bgr, ColorConversionCodes.BGRA2BGR);

                    var input = new float[640 * 640 * 3];
                    unsafe
                    {
                        byte* ptr = (byte*)bgr.DataPointer;
                        for (int i = 0; i < 640 * 640; i++)
                        {
                            input[i] = ptr[i * 3] / 255.0f;
                            input[i + 640 * 640] = ptr[i * 3 + 1] / 255.0f;
                            input[i + 2 * 640 * 640] = ptr[i * 3 + 2] / 255.0f;
                        }
                    }
                    return input;
                }
            }
        }

        private List<Detection> ApplyNMS(List<Detection> detections, float nmsThreshold)
        {
            var sortedDetections = detections.OrderByDescending(x => x.Confidence).ToList();
            var selectedDetections = new List<Detection>();

            while (sortedDetections.Count > 0)
            {
                var detection = sortedDetections[0];
                selectedDetections.Add(detection);
                sortedDetections.RemoveAt(0);

                sortedDetections = sortedDetections.Where(x =>
                    CalculateIoU(detection.BoundingBox, x.BoundingBox) < nmsThreshold).ToList();
            }

            return selectedDetections;
        }

        private float CalculateIoU(OpenCvSharp.Rect box1, OpenCvSharp.Rect box2)
        {
            int xA = Math.Max(box1.X, box2.X);
            int yA = Math.Max(box1.Y, box2.Y);
            int xB = Math.Min(box1.X + box1.Width, box2.X + box2.Width);
            int yB = Math.Min(box1.Y + box1.Height, box2.Y + box2.Height);

            if (xB < xA || yB < yA)
                return 0;

            float intersectionArea = (xB - xA) * (yB - yA);
            float box1Area = box1.Width * box1.Height;
            float box2Area = box2.Width * box2.Height;

            return intersectionArea / (box1Area + box2Area - intersectionArea);
        }

        private async void ProcessFrame(byte[] imageData, int width, int height)
        {
            if (isProcessing || session == null) return;

            lock (processingLock)
            {
                if (isProcessing) return;
                isProcessing = true;
            }

            try
            {
                using (Mat frame = new Mat(height, width, MatType.CV_8UC4, imageData))
                {
                    float[] preprocessedData = PreprocessImage(frame);
                    var inputTensor = new DenseTensor<float>(preprocessedData, new[] { 1, 3, 640, 640 });
                    var inputs = new List<NamedOnnxValue> {
                        NamedOnnxValue.CreateFromTensor(session.InputMetadata.Keys.First(), inputTensor)
                    };

                    using (var results = session.Run(inputs))
                    {
                        var output = results.First().AsTensor<float>();
                        var detections = new List<Detection>();
                        float scale_x = width / 640.0f;
                        float scale_y = height / 640.0f;

                        int numBoxes = output.Dimensions[2];
                        for (int i = 0; i < numBoxes; i++)
                        {
                            float confidence = output[0, 4, i];
                            if (confidence > 0.25f)
                            {
                                float cx = output[0, 0, i] * width;
                                float cy = output[0, 1, i] * height;
                                float w = output[0, 2, i] * width;
                                float h = output[0, 3, i] * height;

                                float x1 = cx - w / 2;
                                float y1 = cy - h / 2;

                                float[] classScores = new float[classNames.Length];
                                for (int j = 0; j < classNames.Length; j++)
                                {
                                    classScores[j] = output[0, 4 + j, i];
                                }

                                int classId = Array.IndexOf(classScores, classScores.Max());
                                float maxScore = classScores[classId];

                                if (maxScore > 0.25f)
                                {
                                    detections.Add(new Detection
                                    {
                                        BoundingBox = new OpenCvSharp.Rect(
                                            (int)x1,
                                            (int)y1,
                                            (int)w,
                                            (int)h
                                        ),
                                        Confidence = maxScore,
                                        ClassId = classId,
                                        ClassName = classNames[classId]
                                    });
                                }
                            }
                        }

                        var finalDetections = ApplyNMS(detections, 0.45f);

                        bool drowningDetected = false;
                        foreach (var det in finalDetections)
                        {
                            if (det.ClassName == "Drowning" && det.Confidence > 0.25f)
                            {
                                var currentTime = System.DateTime.Now;
                                if (!lastDrowningDetectionTime.HasValue ||
                                    (currentTime - lastDrowningDetectionTime.Value) > drowningAlertCooldown)
                                {
                                    lastDrowningDetectionTime = currentTime;
                                    drowningDetected = true;

                                    if (currentLocation.HasValue)
                                    {
                                        string locationMessage = $"警告：检测到有人溺水!\n位置：\n纬度: {currentLocation.Value.latitude:F6}\n经度: {currentLocation.Value.longitude:F6}";
                                        System.Diagnostics.Debug.WriteLine(locationMessage);

                                        await Dispatcher.RunAsync(CoreDispatcherPriority.Normal, () =>
                                        {
                                            AlertText.Text = locationMessage;
                                            AlertText.Foreground = new Windows.UI.Xaml.Media.SolidColorBrush(Windows.UI.Colors.Red);
                                        });

                                        if (!frontLEDsOn)
                                        {
                                            await ToggleLight(false);
                                        }
                                    }
                                }
                            }
                            else if (det.ClassName == "Swimming" && det.Confidence > 0.25f)
                            {
                                if (currentLocation.HasValue)
                                {
                                    string swimmingMessage = $"检测到有人游泳\n位置：\n纬度: {currentLocation.Value.latitude:F6}\n经度: {currentLocation.Value.longitude:F6}";
                                    System.Diagnostics.Debug.WriteLine(swimmingMessage);

                                    await Dispatcher.RunAsync(CoreDispatcherPriority.Normal, () =>
                                    {
                                        // 可以选择在UI上显示信息，或者只是打印到调试窗口
                                        // 这里选择显示在UI上，使用不同的颜色区分
                                        AlertText.Text = swimmingMessage;
                                        AlertText.Foreground = new Windows.UI.Xaml.Media.SolidColorBrush(Windows.UI.Colors.Yellow);
                                    });
                                }
                            }
                            Cv2.Rectangle(frame, det.BoundingBox, new Scalar(0, 255, 0), 2);
                            string label = $"{det.ClassName} {det.Confidence:F2}";
                            var labelSize = Cv2.GetTextSize(label, HersheyFonts.HersheySimplex, 0.6, 1, out int baseline);

                            Cv2.Rectangle(frame,
                                new OpenCvSharp.Point(det.BoundingBox.X, det.BoundingBox.Y - labelSize.Height - 10),
                                new OpenCvSharp.Point(det.BoundingBox.X + labelSize.Width, det.BoundingBox.Y),
                                new Scalar(0, 255, 0), -1);

                            Cv2.PutText(frame, label,
                                new OpenCvSharp.Point(det.BoundingBox.X, det.BoundingBox.Y - 5),
                                HersheyFonts.HersheySimplex, 0.6, new Scalar(0, 0, 0), 2);
                        }
                        int DetectTimes = 0;
                        if (!drowningDetected)
                        {
                            DetectTimes += 1;
                            if (DetectTimes > 10)
                            {
                                DetectTimes = 0;
                                await Dispatcher.RunAsync(CoreDispatcherPriority.Normal, () =>
                                {
                                    AlertText.Text = "";
                                });
                            }
                            
                        }

                        await Dispatcher.RunAsync(CoreDispatcherPriority.Normal, () =>
                        {
                            try
                            {
                                if (writeableBmp == null || writeableBmp.PixelWidth != width || writeableBmp.PixelHeight != height)
                                {
                                    writeableBmp = new WriteableBitmap(width, height);
                                }

                                using (Stream stream = writeableBmp.PixelBuffer.AsStream())
                                {
                                    byte[] frameData = frame.ToBytes();
                                    stream.Write(frameData, 0, frameData.Length);
                                }

                                writeableBmp.Invalidate();
                                DetectionOverlay.Source = writeableBmp;
                            }
                            catch (Exception ex)
                            {
                                System.Diagnostics.Debug.WriteLine($"UI Update Error: {ex.Message}");
                            }
                        });
                    }
                }
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"Processing Error: {ex.Message}");
                System.Diagnostics.Debug.WriteLine(ex.StackTrace);
            }
            finally
            {
                lock (processingLock)
                {
                    isProcessing = false;
                }
            }
        }

        private void ReceiveDecodedData(byte[] data, int width, int height)
        {
            Task.Run(() => ProcessFrame(data, width, height));
        }

        private void OnCameraTypeChanged(object sender, CameraTypeMsg? value)
        {
            if (value != null)
            {
                switch (value.Value.value)
                {
                    case CameraType.MAVIC_2_ZOOM:
                        this.videoParser.SetCameraSensor(AircraftCameraType.Mavic2Zoom);
                        break;
                    case CameraType.MAVIC_2_PRO:
                        this.videoParser.SetCameraSensor(AircraftCameraType.Mavic2Pro);
                        break;
                    default:
                        this.videoParser.SetCameraSensor(AircraftCameraType.Others);
                        break;
                }
            }
        }

        private async void TakeOffButton_Click(object sender, RoutedEventArgs e)
        {
            var flightController = DJISDKManager.Instance.ComponentManager.GetFlightControllerHandler(0, 0);
            if (flightController != null)
            {
                var result = await flightController.StartTakeoffAsync();
                if (result == SDKError.NO_ERROR)
                {
                    System.Diagnostics.Debug.WriteLine("Take off command sent successfully.");
                }
                else
                {
                    System.Diagnostics.Debug.WriteLine("Failed to send take off command: " + result.ToString());
                }
            }
        }

        private async void LandButton_Click(object sender, RoutedEventArgs e)
        {
            var flightController = DJISDKManager.Instance.ComponentManager.GetFlightControllerHandler(0, 0);
            if (flightController != null)
            {
                var result = await flightController.StartAutoLandingAsync();
                if (result == SDKError.NO_ERROR)
                {
                    System.Diagnostics.Debug.WriteLine("Land command sent successfully.");
                }
                else
                {
                    System.Diagnostics.Debug.WriteLine("Failed to send land command: " + result.ToString());
                }
            }
        }

        private async Task ToggleLight(bool enable)
        {
            var flightController = DJISDKManager.Instance.ComponentManager.GetFlightControllerHandler(0, 0);
            if (flightController != null)
            {
                LEDsSettings ledSettings = new LEDsSettings
                {
                    frontLEDsOn = enable,
                    statusIndicatorOn = true
                };

                var result = await flightController.SetLEDsSettingsAsync(ledSettings);
                if (result == SDKError.NO_ERROR)
                {
                    frontLEDsOn = enable;
                    System.Diagnostics.Debug.WriteLine(enable ? "Front LEDs turned on." : "Front LEDs turned off.");
                }
            }
        }

        private async void ToggleLightButton_Click(object sender, RoutedEventArgs e)
        {
            await ToggleLight(!frontLEDsOn);
        }
    }
}