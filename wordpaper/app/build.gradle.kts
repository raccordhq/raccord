plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "app.wordpaper"
    compileSdk = 34

    defaultConfig {
        applicationId = "app.wordpaper"
        minSdk = 26
        targetSdk = 34
        versionCode = 2
        versionName = "0.2.0"
    }

    buildFeatures {
        buildConfig = true
    }

    // foss: everything unlocked (sideload builds). store: 5 free styles,
    // premium scene styles behind rewarded ads, editor behind a one-time
    // purchase — with stub ad/billing gates until the real SDKs are wired.
    flavorDimensions += "dist"
    productFlavors {
        create("foss") {
            dimension = "dist"
            buildConfigField("boolean", "MONETIZED", "false")
        }
        create("store") {
            dimension = "dist"
            buildConfigField("boolean", "MONETIZED", "true")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Sideload-friendly signing; replace with a real keystore before any store upload.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    lint {
        checkReleaseBuilds = false
        abortOnError = false
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.recyclerview:recyclerview:1.3.2")
    implementation("androidx.work:work-runtime-ktx:2.9.1")

    testImplementation("junit:junit:4.13.2")
    // Real org.json for JVM unit tests (the android.jar stub throws at runtime).
    testImplementation("org.json:json:20240303")
}
