import java.net.URI

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// The StatsPro website the app opens. Change it when building:
//   ./gradlew assembleRelease -PstatsproUrl=https://your-app.streamlit.app
// or with the STATSPRO_URL environment variable (the GitHub workflow reads the repository
// variable of the same name, so a new address needs no code change).
val defaultUrl = "https://statistical-analysis-app-7axetqtx75ncuu7fr8irxj.streamlit.app"
val siteUrl: String = ((findProperty("statsproUrl") as String?)?.takeIf { it.isNotBlank() }
    ?: System.getenv("STATSPRO_URL")?.takeIf { it.isNotBlank() }
    ?: defaultUrl).trim().trimEnd('/')
URI(siteUrl).let { uri ->
    require(uri.scheme == "https" && !uri.host.isNullOrBlank()) {
        "The StatsPro address must start with https:// (got \"$siteUrl\")."
    }
}

// Each GitHub build gets a higher version number, so a new APK installs over the old one.
val buildNumber: Int = (System.getenv("GITHUB_RUN_NUMBER") ?: "1").toInt()

android {
    namespace = "com.junaidahmed.statspro"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.junaidahmed.statspro"
        minSdk = 24
        targetSdk = 35
        versionCode = buildNumber
        versionName = "1.0.$buildNumber"
        buildConfigField("String", "SITE_URL", "\"$siteUrl\"")
    }

    signingConfigs {
        create("release") {
            // Your own private key, from GitHub secrets (see android/README.md), when it's set.
            // Otherwise the shared test key in app/signing/: fine for using the app and passing it
            // to friends, but not for Google Play.
            val ownKey = System.getenv("STATSPRO_KEYSTORE_FILE")
            if (!ownKey.isNullOrBlank()) {
                storeFile = file(ownKey)
                storePassword = System.getenv("STATSPRO_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("STATSPRO_KEY_ALIAS")
                keyPassword = System.getenv("STATSPRO_KEY_PASSWORD")
            } else {
                storeFile = file("signing/statspro-shared-test.jks")
                storePassword = "statspro-test"
                keyAlias = "statspro-test"
                keyPassword = "statspro-test"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.getByName("release")
        }
        debug {
            // Used only by the automatic emulator check; it installs beside the real app.
            applicationIdSuffix = ".debug"
        }
    }

    buildFeatures {
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.core:core-splashscreen:1.0.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.webkit:webkit:1.12.1")
    implementation("com.google.android.material:material:1.12.0")
}
