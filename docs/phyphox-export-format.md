# phyphox export format and remote interface

Verified on 2026-12-12 by reading the current `master` branches of the phyphox apps and the official
phyphox docs, then checked against real Android exports published by other phyphox users (section 6).
We did not record with our own phones yet: open one export from each team phone before the hackathon
and compare it with this page (it takes two minutes, see the checklist at the end).

## Sources (all read directly)

| What | URL |
|---|---|
| Android CSV/Excel export code | https://github.com/phyphox/phyphox-android/blob/master/app/src/main/java/de/rwth_aachen/phyphox/DataExport.java |
| Android parser (export names are not translated) | https://github.com/phyphox/phyphox-android/blob/master/app/src/main/java/de/rwth_aachen/phyphox/PhyphoxFile.java (`exportBlockParser`, `setBlockParser`) |
| Android multi-sensor "simple experiment" creator | https://github.com/phyphox/phyphox-android/blob/master/app/src/main/java/de/rwth_aachen/phyphox/ExperimentList/handler/SimpleExperimentCreator.java |
| Android remote server | https://github.com/phyphox/phyphox-android/blob/master/app/src/main/java/de/rwth_aachen/phyphox/RemoteServer.java |
| iOS export code | https://github.com/phyphox/phyphox-ios/blob/master/phyphox-iOS/phyphox/Experiments/Export/ExperimentExportSet.swift and `ExperimentExport.swift` in the same folder |
| iOS remote server | https://github.com/phyphox/phyphox-ios/blob/master/phyphox-iOS/phyphox/UI/MainView/ExperimentView/WebServer/ExperimentWebServer.swift |
| Built-in experiment definitions (they define the CSV headers) | https://github.com/phyphox/phyphox-experiments (`accelerometer.phyphox`, `linear_accelerometer.phyphox`, `gyroscope.phyphox`, `magnetometer.phyphox`, `pressure.phyphox`, `light.phyphox`, `gps.phyphox`) |
| Remote interface docs (the old wiki page now redirects here) | https://phyphox.org/docs/remote-interface/ and its machine-readable reference https://phyphox.org/docs/remote-interface/openapi.yaml (API version 1.1.0) |

## 1. File structure of a CSV export

Both apps produce the same structure.

A normal export (menu "Export data", any CSV option) is ONE `.zip` file containing:

- one CSV per **export set** of the experiment, named `<set name>.csv`;
- `meta/device.csv` with the header `"property","value"` (Android: rows such as `version`, `build`,
  `deviceModel`, `deviceBrand`, ... and per-sensor rows like `accelerometer Name`, `accelerometer MinDelay`);
- `meta/time.csv` with the header `"event","experiment time","system time","system time text"`.
  Rows are `START` / `PAUSE` events. `experiment time` is in seconds (same clock as the `Time (s)`
  column), `system time` is Unix time in seconds with millisecond resolution. Use it to align two phones.

Which sets exist depends on the experiment:

- Every built-in single-sensor experiment ("Acceleration with g", "Gyroscope (Rotation Rate)", ...)
  has one set called `Raw Data`, so the zip contains `Raw Data.csv`. The file name does NOT tell
  you which sensor it was: the column headers do.
- A multi-sensor experiment you build yourself in the app ("+" button, "Simple experiment",
  Android source checked; the iOS creator was not checked) has one set per sensor, named
  `Accelerometer`, `Gyroscope`, `Linear Acceleration`, `Magnetometer`, `Gravity`, `Pressure`, `Light`,
  `Proximity`, `Temperature`, `Humidity`, `Location`, `Orientation`.

The in-app export of a single graph (the graph's own menu) writes a bare `.csv` without zip and
without the meta folder (Android "minimalistic" export, `text/csv`). The remote interface never does that.

Each sensor has its own `Time (s)` column. Different sensors are NOT sampled at the same time stamps,
time stamps are slightly irregular (the OS delivers samples at its own pace) and the rate depends on
the phone. Time is in seconds since the first start of the measurement, pauses are not counted.

## 2. CSV dialects

The export dialog (and the remote interface, by index) offers exactly these formats, in this order,
identical on Android and iOS:

| Index | Menu text | Separator | Decimal |
|---|---|---|---|
| 0 | Excel | - | - |
| 1 | CSV (Comma, decimal point) | `,` | `.` |
| 2 | CSV (Tabulator, decimal point) | tab | `.` |
| 3 | CSV (Semicolon, decimal point) | `;` | `.` |
| 4 | CSV (Tabulator, decimal comma) | tab | `,` |
| 5 | CSV (Semicolon, decimal comma) | `;` | `,` |

Use **"CSV (Comma, decimal point)"**. `hackkit.io.load_phyphox` also detects the other four.

Details from the code:

- Header line: every column name in double quotes, joined by the separator. No index column.
- Numbers are in scientific notation: Android uses the Java pattern `0.000000000E0`
  (for example `1.234567890E-2`, `9.810000000E0`), iOS uses 10 significant digits in scientific style.
  Both parse with `float()` / `pandas.read_csv` (with `decimal=","` for the decimal-comma variants).
- A set has as many rows as its longest column; shorter columns are padded with the text `NaN`.
- Column names starting with `=`, `+`, `-` or `@` get a leading `'` (spreadsheet formula-injection
  guard). The standard sensor names are not affected.
- Set and column names are NOT translated: the Android parser reads the `name` attributes raw, and
  the built-in experiments only translate titles, descriptions and graph labels. A Turkish phone
  still exports `Time (s)` and `Acceleration x (m/s^2)` (iOS parser not checked for this).

## 3. Column headers

Built-in experiments (set `Raw Data`), copied from the `.phyphox` files:

| Experiment (app title) | Columns |
|---|---|
| Acceleration with g | `Time (s)`, `Acceleration x (m/s^2)`, `Acceleration y (m/s^2)`, `Acceleration z (m/s^2)`, `Absolute acceleration (m/s^2)` |
| Acceleration (without g) | `Time (s)`, `Linear Acceleration x (m/s^2)`, `Linear Acceleration y (m/s^2)`, `Linear Acceleration z (m/s^2)`, `Absolute acceleration (m/s^2)` |
| Gyroscope (Rotation Rate) | `Time (s)`, `Gyroscope x (rad/s)`, `Gyroscope y (rad/s)`, `Gyroscope z (rad/s)`, `Absolute (rad/s)` |
| Magnetometer | `Time (s)`, `Magnetic Field x (µT)`, `Magnetic Field y (µT)`, `Magnetic Field z (µT)`, `Absolute field (µT)` |
| Pressure | `Time (s)`, `Pressure (hPa)` |
| Light | `Time (s)`, `Illuminance (lx)` |
| Location (GPS) | `Time (s)`, `Latitude (°)`, `Longitude (°)`, `Altitude (m)`, `Altitude WGS84 (m)`, `Speed (m/s)`, `Direction (°)`, `Distance (km)`, `Horizontal Accuracy (m)`, `Vertical Accuracy (m)`, `Satellites` |

Multi-sensor "simple experiment" (Android), one CSV per sensor, no "Absolute" column:

| Set / file | Columns |
|---|---|
| `Accelerometer` | `Time (s)`, `Acceleration x (m/s^2)`, `Acceleration y (m/s^2)`, `Acceleration z (m/s^2)` |
| `Gyroscope` | `Time (s)`, `Gyroscope x (rad/s)`, `Gyroscope y (rad/s)`, `Gyroscope z (rad/s)` |
| `Linear Acceleration` | `Time (s)`, `Linear Acceleration x (m/s^2)`, `Linear Acceleration y (m/s^2)`, `Linear Acceleration z (m/s^2)` |
| `Magnetometer` | `Time (s)`, `Magnetic field x (µT)`, ... (lower-case "field", unlike the built-in experiment) |
| `Gravity` | `Time (s)`, `Acceleration x (m/s^2)`, ... (same headers as `Accelerometer`: only the set name tells them apart) |
| `Orientation` | `Time (s)`, `w`, `x`, `y`, `z`, `Direct (°)`, `Yaw (°)`, `Pitch (°)`, `Roll (°)` |
| `Location` | `Time (s)`, `Latitude (°)`, `Longitude (°)`, `Height (m)`, `Velocity (m/s)`, `Direction (°)`, `Horizontal Accuracy (m)`, `Vertical Accuracy (m)` |
| `Pressure`, `Light`, `Proximity`, `Temperature`, `Humidity` | `Time (s)` plus `Pressure (hPa)`, `Illuminance (lx)`, `Distance (cm)`, `Temperature (°C)`, `Relative Humidity (%)` |

How `hackkit.io` names them (case-insensitive match on the part before the unit):

| phyphox header | hackkit column |
|---|---|
| `Time (s)` | `t` |
| `Acceleration x/y/z` | `acc_x/acc_y/acc_z` (or `grav_*` when the set is called `Gravity`) |
| `Linear Acceleration x/y/z` | `lacc_x/lacc_y/lacc_z` |
| `Gyroscope x/y/z` | `gyr_x/gyr_y/gyr_z` |
| `Magnetic Field x/y/z` (any case) | `mag_x/mag_y/mag_z` |
| `Absolute ...` | `<prefix>_abs`, where the prefix comes from the x/y/z columns of the same file (`acc_abs`, `lacc_abs`, `gyr_abs`, `mag_abs`) |
| `Pressure`, `Illuminance` | `pressure`, `illuminance` |
| anything else | snake_case of the name without the unit (`Latitude (°)` -> `latitude`, `Yaw (°)` -> `yaw`) |

Physics reminder: "Acceleration with g" includes gravity (a phone lying flat reads about +9.81 m/s^2
on z). "Linear Acceleration" is the phone's own sensor-fusion estimate with gravity removed. Axes are
fixed to the phone body (x to the right, y up along the screen, z out of the screen), so the values
depend on how the phone is held or carried. That is why orientation-independent features
(magnitude) are useful when people carry the phone differently.

## 4. Excel export

The Excel option writes **`.xlsx`** (phyphox's own `XlsxWriter`, MIME type
`application/vnd.openxmlformats-officedocument.spreadsheetml.sheet`), not legacy `.xls`. One sheet per
export set with the same headers, plus the sheets `Metadata Device` and `Metadata Time`. Padding cells
contain the string `NaN`. pandas reads it with `openpyxl`, which is installed here and in Colab, and
`load_phyphox` supports it. CSV is still recommended (smaller, plain text, easy to inspect).

## 5. Remote access (REST API)

Turn it on in the experiment's menu: "Allow remote access". The app then shows the URL to use.
Phone and laptop must be on the same network (the phone's own hotspot works; eduroam often blocks
device-to-device traffic).

Port (from the server code): Android starts at **8080** and counts upwards (8081 ... 8180) if the
port is busy. iPhone starts at **80** and falls back to 8080 ... 8180. Both can be changed in the app
settings. Always copy the URL the app displays.

Every endpoint accepts GET and POST. Endpoints used by `scripts/phyphox_pull.py`:

| Request | Response | Notes |
|---|---|---|
| `GET /config` | JSON: `title`, `localTitle`, `buffers` (`[{"name","size"}]`), `inputs`, `export` (`[{"set": name, "sources": [{"label","buffer"}]}]`) | The `export` list is the best guide to which buffers hold good data. |
| `GET /get?<buf>=full&<buf2>=full` | JSON `{"buffer": {"<buf>": {"size", "updateMode", "buffer": [values]}}, "status": {"session", "measuring", "timedRun", "countDown"}}` | `?buf` alone returns only the last value; `buf=12.5` returns values after the first one above 12.5; `buf2=12.5\|buf` applies the threshold to another buffer (encode `\|` as `%7C`). Non-finite values are `null`. Unknown buffer names are skipped. |
| `GET /control?cmd=start` | `{"result": true}` or `{"result": false}` | Starts the measurement (or the countdown if a timed run is set). `false` if the phone refused. |
| `GET /control?cmd=stop` | `{"result": true}` | |
| `GET /control?cmd=clear` | `{"result": true}` | Clears the data (same as the trash button) and stops a running measurement. |
| `GET /export?format=<0..5>` | The export file with a `Content-Disposition: attachment` header | Format index as in section 2. Formats 1-5 always return the full ZIP (`application/zip`), format 0 the `.xlsx`. A missing or bad index still answers HTTP 200 but with JSON `{"error": "Invalid format."}` or `{"error": "Format out of range."}`, so check the content type. On Android all export sets are always included. |
| `GET /meta`, `GET /time` | JSON device information, JSON list of START/PAUSE events | |

Other endpoints (not used here): `/`, `/style.css`, `/logo`, `/res`, `/set` (POST a JSON body to
write whole buffers), `/control?cmd=set&buffer=<name>&value=<v>` and `/control?cmd=trigger&element=<i>`.

Example with curl:

```bash
curl --connect-timeout 3 -m 5  "http://192.168.43.1:8080/control?cmd=clear"
curl --connect-timeout 3 -m 5  "http://192.168.43.1:8080/control?cmd=start"
curl --connect-timeout 3 -m 5  "http://192.168.43.1:8080/control?cmd=stop"
curl --connect-timeout 3 -m 60 "http://192.168.43.1:8080/export?format=1" -o walk_1.zip
```

## 6. Tested on real exports (2026-12-12)

Openly licensed exports downloaded to `data/external/phyphox_real/` (gitignored) and loaded with
`load_phyphox`, `read_meta`, `merge_sensors` and `load_recordings`:

| Source (license) | What | Device, app version (from `meta/device.csv`) |
|---|---|---|
| https://github.com/SatooRu65536/sensing-logs (MIT), folder `2023-05/run` | `Accelerometer.csv`, `Gyroscope.csv`, `Pressure.csv`, `meta/` | Pixel 5, Android 11, phyphox 1.1.11 |
| same repo, `2023-12/walk` and `2023-09/tokyo-station-bus-none` | 9 sets: `Accelerometer`, `Gyroscope`, `Linear Acceleration`, `Magnetometer`, `Pressure`, `Temperature`, `Light`, `Proximity`, `Location`, plus `meta/` | Pixel 6a, Android 13, phyphox 1.1.12 |
| https://zenodo.org/records/21965154 (CC BY 4.0), `DATA1_Accelerometer.csv` (first 64 kB only) | one set exported on its own | Galaxy Z Fold7, phyphox 1.2 (per the record) |
| https://zenodo.org/records/20641349 (CC BY 4.0), `Licht 2026-02-13 13-34-38.xls` | an Excel file of a light measurement | legacy `.xls`; its file properties show Windows and Excel editing time, so it was most likely re-saved in Excel. It does not show that phyphox writes `.xls` |

The GitHub repo stores extracted folders, so we also re-zipped them with the export layout
(`<set>.csv` at the top, `meta/`) to test the zip path.

Confirmed: quoted header, comma separator, Android number pattern (`1.463048800E-2`), no byte order
mark, one CSV per set named after the set (`Linear Acceleration.csv` has a space), `Magnetic field`
with a lower-case f, the `Location` columns of the table in section 3, `meta/time.csv` with `START` and
`PAUSE` rows, `meta/device.csv` with `property,value` rows (plus sensor names, ranges and delays). The
time column of every set starts near 0 but not at exactly 0, and each sensor starts at a slightly
different time.

New facts that changed the code:

- **Sampling rates differ a lot between sets.** Accelerometer and gyroscope about 420-455 Hz, magnetometer
  100 Hz, pressure 25-50 Hz, linear acceleration and temperature about 56 Hz.
- **Light and Proximity only report changes**: 1 to 8 rows in a 12-28 s recording. **Location** had
  0 rows (header only, no GPS fix indoors) or 2 rows with `NaN` velocity and direction.
- Before the fix, `merge_sensors` on such an "all sensors" export crashed (`array of sample points is
  empty`, `Sensors do not overlap in time`), or would have cut the recording down to the few seconds
  between the first and last light reading. Now continuous sensors (at least 1 Hz) set the time grid
  and are interpolated; sparse sensors are held at their last value; empty tables are skipped; a
  warning lists both. `load_recordings(..., sensors=["acc", "gyr"])` avoids the issue altogether and is
  what notebook 02 does by default (`SENSORS` in the config cell).
- Because accelerometer and gyroscope run at 400+ Hz, `merge_sensors` now low-pass filters every
  continuous sensor that is clearly faster than the target rate (native rate > 1.2 × `rate_hz`) at
  0.4 × `rate_hz` (20 Hz for 50 Hz), zero-phase, at its own rate, before resampling to the target grid
  (anti-aliasing; `antialias_filter=False` switches it off). Sensors at or near the target rate
  (here linear acceleration and temperature at about 56 Hz) are only interpolated.
- `.xls` is rejected with a clear message (`xlrd` is not installed). Use the CSV export.

## 7. Not verified

- No recording with our own phones yet. The real exports above are Android (phyphox 1.1.11, 1.1.12
  and 1.2); no real iPhone export was tested. The remote API was tested only against a mock server.
  Behaviour of other app versions was not checked (the code above is the current `master`, docs API
  version 1.1.0, `/set` since app 1.2.1).
- The iOS multi-sensor experiment creator was not checked (it may name sets differently).
- The default export file name (user-configurable template, `FileNameFormat`); our tools rename the
  file anyway.
- Sampling rates on the team's phones (device dependent; 420-455 Hz for the accelerometer on the
  three Android phones above; see `meta/device.csv` and the median time step of the data).

## 8. Two-minute check with a real phone

1. Open "Acceleration with g", record 5 s, Export -> "CSV (Comma, decimal point)".
2. Unzip: expect `Raw Data.csv`, `meta/device.csv`, `meta/time.csv`.
3. `uv run python -c "from hackkit.io import load_phyphox; print(load_phyphox('file.zip'))"`
   should print one DataFrame with columns `t, acc_x, acc_y, acc_z, acc_abs`.
