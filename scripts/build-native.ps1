param(
    [string]$NdkDir = "",
    [string]$CmakeDir = ""
)

$ErrorActionPreference = "Stop"
$sdkRoot = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { Join-Path $env:LOCALAPPDATA "Android\Sdk" }
if (-not $NdkDir) {
    $NdkDir = (Get-ChildItem (Join-Path $sdkRoot "ndk") -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
}
if (-not $CmakeDir) {
    $CmakeDir = (Get-ChildItem (Join-Path $sdkRoot "cmake") -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
}
$cmake = Join-Path $CmakeDir "bin\cmake.exe"
$ninja = Join-Path $CmakeDir "bin\ninja.exe"
$toolchain = Join-Path $NdkDir "build\cmake\android.toolchain.cmake"
$moduleRoot = Split-Path -Parent $PSScriptRoot
$srcDir = Join-Path $moduleRoot "src\main\cpp"
$jniLibs = Join-Path $moduleRoot "src\main\jniLibs"
$buildRoot = Join-Path $moduleRoot "build\native-prebuilt"

foreach ($abi in @("armeabi-v7a", "arm64-v8a")) {
    $abiBuild = Join-Path $buildRoot $abi
    $abiOut = Join-Path $jniLibs $abi
    New-Item -ItemType Directory -Force $abiBuild, $abiOut | Out-Null
    & $cmake -S $srcDir -B $abiBuild -G Ninja `
        "-DCMAKE_MAKE_PROGRAM=$ninja" `
        "-DCMAKE_TOOLCHAIN_FILE=$toolchain" `
        "-DANDROID_ABI=$abi" `
        "-DANDROID_PLATFORM=android-30" `
        "-DCMAKE_BUILD_TYPE=Release"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $cmake --build $abiBuild --config Release
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $strip = Join-Path $NdkDir "toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe"
    $so = Join-Path $abiBuild "libcustom_wake_trainer.so"
    & $strip --strip-unneeded $so
    Copy-Item -Force $so (Join-Path $abiOut "libcustom_wake_trainer.so")
    Get-Item (Join-Path $abiOut "libcustom_wake_trainer.so") | Select-Object FullName, Length
}
