# StatsPro for Android

A small Android app that opens StatsPro full-screen, like any other app on the phone.
It is a window around the live StatsPro website, so the analysis runs on the server and
the app needs an internet connection.

## Download

Get **StatsPro.apk** from the [latest release](https://github.com/Junaid-Ahmed-Rupok/statistical-analysis-app/releases/latest/download/StatsPro.apk),
open it on the phone and allow installing from this source when asked (Android 7 or newer).

## What the app adds

- App icon, splash screen and an "Opening StatsPro…" screen while the server starts
- CSV upload from the phone's files
- Downloads (PDF, Excel, CSV, Markdown, scripts, models) saved to the phone's Downloads, with an Open button
- An offline screen that reloads by itself when the internet comes back
- Links to other sites and email open in the phone's own apps
- Back asks once more before closing, because closing ends the StatsPro session

## How it is built

`.github/workflows/android.yml` builds the APK on every change under `android/`, checks it on an
Android emulator (opens StatsPro, loads the sample dataset, opens the file picker, saves a
download) and publishes it on the Releases page.

To build it yourself: install Android Studio (or the Android SDK and JDK 17), then

```bash
cd android
./gradlew assembleRelease                                   # app/build/outputs/apk/release/
./gradlew assembleRelease -PstatsproUrl=https://your-app.streamlit.app   # another address
```

The workflow uses the repository variable `STATSPRO_URL` when it is set.

## Signing

APKs are signed with a shared test key (`app/signing/statspro-shared-test.jks`, password
`statspro-test`). That is fine for installing the app and sharing it, but not for Google Play.
For Google Play, make your own key and add these repository secrets; the workflow then uses it:

| Secret | What it holds |
|---|---|
| `STATSPRO_KEYSTORE_BASE64` | the `.jks` file, base64 encoded |
| `STATSPRO_KEYSTORE_PASSWORD` | the keystore password |
| `STATSPRO_KEY_ALIAS` | the key alias |
| `STATSPRO_KEY_PASSWORD` | the key password |

A phone that has an APK signed with one key must uninstall it before installing one signed
with another key.
