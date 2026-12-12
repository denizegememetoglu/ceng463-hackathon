# phyphox practical guide

phyphox ("physical phone experiments", RWTH Aachen University) is a free app for Android and iOS that records the phone's sensors, plots them live, and exports the data. This page covers what matters for collecting ML data in a 3-hour hackathon. Export file layout and column names: [phyphox-export-format.md](phyphox-export-format.md). Collection protocol: [playbook.md](playbook.md#data-collection-protocol).

**How this was verified (2026-12-12).** Official pages: https://phyphox.org/sensors/, https://phyphox.org/faq/, https://phyphox.org/remote-control/, https://phyphox.org/docs/remote-interface/. Built-in experiment definitions: https://github.com/phyphox/phyphox-experiments (titles, descriptions and sensor types read from the `.phyphox` files). App behaviour: current `master` source of https://github.com/phyphox/phyphox-android and https://github.com/phyphox/phyphox-ios (`Experiment.java`, `SensorInput.java`, `RemoteServer.java`, `DataExport.java`, `res/values/strings.xml`, `AndroidManifest.xml`; `ExperimentPageViewController.swift`, `ExperimentSensorInput.swift`, `MotionSession.swift`, `ExperimentWebServer.swift`). Your installed version may differ. Items marked **UNVERIFIED** could not be confirmed from these sources; test them on your own phone.

## 1. Built-in experiments and their sensors

Coordinate system (https://phyphox.org/sensors/): axes are fixed to the phone body. x points right, y points up along the long side, z points out of the screen (phone held in portrait). The axes do not follow the phone's orientation in the world.

| Experiment (app title) | Category in app | Sensor(s) used | Notes |
|---|---|---|---|
| Acceleration with g | Raw Sensors | accelerometer | Includes gravity: "will report an acceleration of 9.81 m/s² even when the phone is resting" |
| Acceleration (without g) | Raw Sensors | linear_acceleration | Gravity removed by the OS sensor fusion: "reports 0 when the device is resting" |
| Gyroscope (Rotation Rate) | Raw Sensors | gyroscope | Angular velocity in rad/s around x, y, z |
| Magnetometer | Raw Sensors | magnetic_field (+ accelerometer) | µT. Disturbed by the phone's own electronics and nearby metal; may give no data until calibrated (rotate the phone) |
| Pressure | Raw Sensors | pressure (barometer) | hPa. Not on every phone (FAQ: mostly newer/high-end Android, iPhone 6 and later, not iPhone SE) |
| Light | Raw Sensors | light | lx. **Android only** (FAQ). iOS alternative: "Brightness (Luminance)" in Camera category, which measures luminance with the camera, not illuminance |
| Location (GPS) | Raw Sensors | location | Lat/long/altitude/speed; may mix in Wi-Fi/network positions. Privacy-sensitive |
| Audio Amplitude | Acoustics | microphone (48 kHz) | Naive sound pressure level, needs a calibration reference |
| Audio Spectrum | Acoustics | microphone | FFT of the audio signal |
| Audio Scope, Audio Autocorrelation, Frequency History, Doppler Effect, Sonar | Acoustics | microphone (Doppler and Sonar also play sound) | Physics demos, rarely useful for ML here |
| Inclination | Tools | accelerometer (rate 2 Hz, averaged) | Tilt angles derived from gravity; slow |
| Acceleration Spectrum | Tools | accelerometer (as fast as possible) | FFT of acceleration; "maximum detectable frequency depends on the maximum acquisition rate of your sensor" |
| Magnetic Spectrum, Magnetic Ruler | Tools | magnetic_field | |
| Pendulum, Roll | Mechanics | gyroscope | Pendulum requests 50 Hz. FAQ: Roll was removed from iOS in 1.0.13 |
| Spring | Mechanics | linear_acceleration (50 Hz) | |
| Centripetal Acceleration | Mechanics | gyroscope + linear_acceleration | |
| Elevator | Everyday life | pressure + linear_acceleration | Vertical speed from the barometer |
| Applause Meter | Everyday life | microphone | |
| Motion / Proximity / Acoustic / Optical Stopwatch | Timers | linear_acceleration / proximity / microphone / camera | Event timers, not continuous logging |
| Depth Sensor (LiDAR / ToF) | Camera | depth camera | Only on phones with such a sensor |

**Multi-sensor recording.** The "+" button → "Add simple experiment" (Android string; iOS has an equivalent create-experiment screen) builds your own experiment: pick a title, a "Sensor rate (in Hz, 0 = as fast as possible)" and several "Active sensors" (Accelerometer, Linear Acceleration, Gravity, Gyroscope, Magnetic Field, Pressure, Light, Proximity, Temperature, Humidity, Attitude, ...). This is the easiest way to record accelerometer + gyroscope together. Each sensor still gets its own CSV and its own time column ([phyphox-export-format.md](phyphox-export-format.md)), so you must align or resample them.

**Platform availability** (from the iOS source, `ExperimentSensorInput.swift`): light, temperature and humidity are never available on iOS. iOS proximity is binary (near/far; phyphox writes 0 or 5 cm as an estimate). Linear acceleration, gravity and attitude on iOS come from Core Motion sensor fusion. Android availability depends on the phone's hardware.

## 2. Sampling rates

| Fact | Source / status |
|---|---|
| Built-in raw-sensor experiments request the fastest rate the OS gives (no `rate` attribute → period 0 → `registerListener` with 0 µs on Android, interval 0 on iOS) | Verified in experiment files and source |
| In a simple experiment, "0 = as fast as possible"; any other value is a requested rate in Hz | Verified (app string) |
| Android 12+ limits sensors to about 200 Hz for apps without the `HIGH_SAMPLING_RATE_SENSORS` permission; phyphox declares this permission | Verified in the phyphox manifest. The 200 Hz rule itself is Android platform behaviour, not phyphox documentation |
| Typical achieved rates: Android roughly 100-500 Hz for accelerometer/gyroscope depending on the phone; iPhones commonly about 100 Hz | **UNVERIFIED** (not documented by phyphox; widely reported). Measure your own: `1 / df["Time (s)"].diff().median()` |
| Timestamps are irregular and each sensor has its own time base | Verified (export format; see [phyphox-export-format.md](phyphox-export-format.md)) |
| Barometer, light, proximity, GPS are slow (≈1-25 Hz or event-based) | Indicative only; device dependent |

**Implications for ML**
- Different phones in the team will record at different rates. Resample every recording to one common rate (e.g. 50 Hz) before windowing, or compute features that are rate-independent (statistics in seconds, spectral features in Hz). Report the rate you used.
- Nyquist: a signal sampled at fs contains frequencies only up to fs/2. Human movement is mostly below about 20 Hz, so 50 Hz after resampling is usually enough. Strictly, low-pass filter below the new Nyquist frequency before downsampling to avoid aliasing (`scipy.signal.butter` + `sosfiltfilt`, or `scipy.signal.decimate` / `resample_poly`, which filter for you; both need a uniform grid first). `hackkit.io.load_recordings` does this by default: fast sensors are put on a uniform grid at their own rate, low-passed at 20 Hz (zero-phase Butterworth) and then resampled to 50 Hz ([oral-defense-qa.md](oral-defense-qa.md#c-preprocessing-and-signal-processing), C3).
- Window length must be defined in seconds, not samples, if rates differ.

## 3. Start, stop, timed runs

- **Play / pause** button in the toolbar starts and pauses. Pressing play again continues the same recording (a PAUSE/START pair appears in `meta/time.csv`). Use "Clear" (it asks for confirmation) before each new recording.
- **Timed run** (menu ⋮ → "Timed run"): "Start delay (s)" and "Experiment duration (s)". Then the toolbar shows "Start timed run". Optional "Acoustic signals" for countdown, start, running and stop sounds. Use it for every recording: the delay keeps the button press out of the data, the fixed duration gives equal-length recordings, and the sounds tell the subject when to start and stop.
- Over the remote interface, `cmd=start` starts the countdown when a timed run is enabled (official REST docs).
- **Save state** (menu) stores a measurement inside phyphox without exporting (FAQ). Useful as a backup; you still need to export for analysis.

## 4. Remote access

Source: https://phyphox.org/remote-control/, FAQ, Android `strings.xml`.

1. Open the experiment, menu ⋮ → **"Allow remote access"**, confirm the security warning.
2. The app shows the URL at the bottom, e.g. `http://192.168.43.1:8080`. If several addresses are shown (phone on several networks), try each.
3. Open that URL in a modern browser on a laptop **on the same network**. You can start/stop, see live graphs and export from the browser.
4. Command line / script: the REST interface (https://phyphox.org/docs/remote-interface/) has `/control?cmd=start|stop|clear`, `/get?<buffer>=full`, `/export?format=<n>`, `/config`, `/meta`, `/time`. Our `scripts/phyphox_pull.py` wraps this.

| Point | Detail |
|---|---|
| Port | Android starts at 8080 and counts up (8081 ... 8180) if the port is busy; iPhone starts at 80 and falls back to 8080 ... 8180 (server code, see [phyphox-export-format.md](phyphox-export-format.md#5-remote-access-rest-api)). Both are configurable in the app settings. Always use the URL the app displays |
| Export format index | `/export?format=1` is "CSV (Comma, decimal point)" and `format=0` is Excel (`.xlsx`); 2 is CSV tab/point, 3 CSV semicolon/point, 4 CSV tab/comma, 5 CSV semicolon/comma (same order as the export dialog, [phyphox-export-format.md](phyphox-export-format.md#2-csv-dialects)). Any CSV index returns the full ZIP. `scripts/phyphox_pull.py` reads the index from the phone's own web page instead of hard-coding it |
| University Wi-Fi | App warning: "direct access between devices may not be possible on many corporate or university networks." Remote-control page: "Many more professional WIFI setups do not allow for devices to communicate to each other." Expect eduroam to fail |
| Fallback: phone hotspot | Officially recommended. Turn on the phone's hotspot, connect the laptop to it, use the address phyphox shows. Laptop internet traffic then uses mobile data (phyphox itself does not). iPhone hotspot needs an active mobile data connection |
| Security | No encryption or password on the phyphox side (FAQ); on a shared network others can control your experiment. Use a password-protected hotspot |
| App in background | Remote server stops when phyphox leaves the foreground and restarts when you return (Android and iOS source) |
| Latency | FAQ: large university Wi-Fi networks have higher latency; on a normal network well below one second |

**Test this the evening before** with your own hotspot: enable remote access, open the URL on the laptop, start, stop, export.

## 5. Exporting data

- Menu ⋮ → **"Export Data"** → pick data sets → "Choose the data format": Excel (`.xlsx`) or one of five CSV variants: "CSV (Comma, decimal point)", "(Tabulator, decimal point)", "(Semicolon, decimal point)", "(Tabulator, decimal comma)", "(Semicolon, decimal comma)".
- **Use "CSV (Comma, decimal point)".** The result is a ZIP with one CSV per data set plus `meta/device.csv` and `meta/time.csv`. Keep the ZIP as is and name it `data/raw/<subject>/<label>_<trial>.zip`.
- The export goes to the OS share sheet. Fast ways onto a laptop:

| Method | Platform | Comment |
|---|---|---|
| Remote access + `scripts/phyphox_pull.py` or browser export | both | Fastest for many recordings, saves directly with the right name |
| Google Drive / OneDrive upload, then download | both | Works on any network with internet |
| E-mail to yourself | both | Slow but reliable for a few files |
| Quick Share (Nearby Share) | Android → Windows/Chromebook | Needs the desktop app on Windows |
| AirDrop | iOS → Mac | Mac only |
| USB cable | Android (file transfer mode); iOS via Finder/iTunes or Files | Save to the phone's storage first |

The share-sheet targets depend on what is installed on the phone; none of these is specific to phyphox.

- A single graph's own export (graph menu → "Export this dataset") gives a bare CSV without the meta folder. Prefer the full export.

## 6. Pitfalls

| Pitfall | What happens | What to do |
|---|---|---|
| Orientation dependence | x/y/z are phone-body axes, so the same movement gives different per-axis signals if the phone is rotated in the pocket | Fix placement and orientation in the protocol; add orientation-invariant features: magnitude `sqrt(x²+y²+z²)` (phyphox's "Absolute" column), its statistics and spectrum |
| With g vs without g | "with g" contains the gravity vector (≈9.81 m/s² at rest) → it encodes posture (tilt), useful for sit/stand/lie. "without g" removes it via sensor fusion → pure motion, but posture information is lost and fusion adds its own artefacts | Choose deliberately; you can also record both, or estimate gravity with a low-pass filter (< ~0.3 Hz) on the "with g" signal |
| Phone placement | Pocket, hand, wrist and bag give very different signals; a model trained on one placement does not transfer | One placement per study, written in metadata; claim generalisation only to that placement |
| Different phones | Different rates, noise levels, axis calibration, missing sensors | Resample to a common rate; record phone model per file; consider phone as a group in validation; check that all phones have the sensor |
| Clock differences between phones | Each phone's time column starts at 0 at its own start. `meta/time.csv` gives the system (Unix) time of START, but phone clocks can differ by a fraction of a second or more (**UNVERIFIED** magnitude) | Never rely on cross-phone timestamps for labels. If you must align phones, record a sync event (e.g. three sharp taps or a jump) on all phones and align on it |
| Battery saver / power management | Some phones may throttle sensor rates or stop background activity in power-saving mode (**UNVERIFIED** for phyphox; OS dependent) | Turn battery saver off, charge the phone, check the achieved rate in the data |
| Screen off / leaving the app | Source code (Android `onStop`, iOS resign-active handler): the measurement **stops** and the remote server is torn down when phyphox leaves the foreground, which includes pressing the power button or switching apps. Android keeps the screen on while measuring (`FLAG_KEEP_SCREEN_ON`) and has an optional "Proximity lock" setting that blanks the screen in a pocket. On iOS no idle-timer override was found in the source (**UNVERIFIED**), so auto-lock may end a long recording | Keep phyphox in the foreground, do not press the power button; on iPhone set Settings → Display & Brightness → Auto-Lock longer than the recording (or Never during the event); on Android consider "Proximity lock" for pocket recordings; always check the recording length after export |
| Start/stop artefacts | The first and last seconds contain phone handling | Timed run with start delay; trim 1-2 s at both ends in code |
| Irregular sampling and NaN padding | Rows padded with `NaN` when sets differ in length; uneven time steps | Drop NaN rows per sensor, then interpolate onto a uniform time grid |
| Magnetometer | Strong local disturbances (laptops, desks, steel) | Avoid as an ML feature unless the task is about magnetism |
| Sensor missing | "Sensor not available" warning; no data | Test every phone with the chosen experiment before collecting |

## 7. Not verified

- Typical achieved sampling rates per device, and whether battery saver throttles them.
- iOS screen auto-lock behaviour during a measurement (no idle-timer code found in the source; test it).
- iOS export-format index list for `/export` (the iOS code says its error messages match Android; the list itself was not read).
- Size of clock offsets between phones.
- Exact menu wording on iOS (strings above are from the Android app; iOS wording may differ slightly).
