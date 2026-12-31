import java.net.URI
import java.security.MessageDigest

plugins {
    id("com.android.library") version "9.5.3"
    id("maven-publish")
}

group = "com.github.nuitsjp"
version = providers.gradleProperty("releaseVersion").getOrElse("0.1.0-SNAPSHOT")

val ortVersion = "1.24.3"

// Embed MIT license & CC BY 4.0 dataset attribution inside the distributed AAR.
val noticeDir = layout.buildDirectory.dir("generated/notices")
val prepareNotices = tasks.register<Sync>("prepareNotices") {
    into(noticeDir)
    into("echo-muse-custom-wake") {
        from(layout.projectDirectory.files("LICENSE", "THIRD_PARTY_NOTICES.md"))
    }
}

// Fetch openWakeWord ONNX models ONLY for host unit tests (never bundled into the published AAR).
val testWakeAssets = layout.buildDirectory.dir("generated/testWakeAssets")
val prepareTestWakeAssets = tasks.register("prepareTestWakeAssets") {
    val base = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
    val files = mapOf(
        "melspectrogram.onnx" to ("$base/melspectrogram.onnx" to
            "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f"),
        "embedding_model.onnx" to ("$base/embedding_model.onnx" to
            "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f"),
    )
    val offline = gradle.startParameter.isOffline
    val dir = testWakeAssets.get().dir("wake").asFile
    val cache = rootProject.file(".gradle/wake-assets")
    inputs.property("assets", files.toString())
    outputs.dir(dir)
    doLast {
        dir.mkdirs()
        cache.mkdirs()
        for ((name, source) in files) {
            val (url, sha) = source
            val cached = cache.resolve(sha)
            val bytes = if (cached.isFile) cached.readBytes() else {
                check(!offline) { "Run unit tests once online to cache $name" }
                URI(url).toURL().openConnection().apply {
                    connectTimeout = 15000
                    readTimeout = 60000
                }.getInputStream().use { it.readBytes() }
            }
            val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
            check(digest.joinToString("") { "%02x".format(it) } == sha) { "Invalid SHA-256 for $name" }
            if (!cached.isFile) cached.writeBytes(bytes)
            dir.resolve(name).writeBytes(bytes)
        }
    }
}

tasks.named("preBuild") { dependsOn(prepareNotices) }
tasks.withType<Test>().configureEach { dependsOn(prepareTestWakeAssets) }

android {
    namespace = "jp.nuits.echomuse.customwake"
    compileSdk = 35
    sourceSets["main"].assets.directories.add(noticeDir.get().asFile.absolutePath)

    defaultConfig {
        minSdk = 30
        consumerProguardFiles("consumer-rules.pro")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }

    publishing {
        singleVariant("release") {
            withSourcesJar()
        }
    }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:$ortVersion")
    testRuntimeOnly("com.microsoft.onnxruntime:onnxruntime:$ortVersion")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.11.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}

afterEvaluate {
    extensions.configure<PublishingExtension> {
        publications.create<MavenPublication>("release") {
            from(components["release"])
            groupId = "com.github.nuitsjp"
            artifactId = "echo-muse-custom-wake"
            version = project.version.toString()
            pom {
                name.set("echo-muse-custom-wake")
                description.set("On-device custom wake-word enrollment, C++17 NEON ensemble training, Muse voice wizard commands, and 5.5-inch smart display UI for Echo Muse.")
                url.set("https://github.com/nuitsjp/echo-muse-custom-wake")
                licenses {
                    license {
                        name.set("MIT License")
                        url.set("https://opensource.org/license/mit")
                    }
                }
            }
        }
    }
}
