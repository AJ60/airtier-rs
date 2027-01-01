fn main() {
    #[cfg(feature = "cuda")]
    compile_cuda();
}

#[cfg(feature = "cuda")]
fn compile_cuda() {
    use std::path::PathBuf;
    use std::process::Command;

    println!("cargo:rerun-if-changed=cuda/kernels.cu");
    println!("cargo:rerun-if-changed=cuda/kernels_gdp.cuh");
    println!("cargo:rerun-if-changed=cuda/iq_tables.cuh");
    println!("cargo:rerun-if-changed=build.rs");
    // Re-run when the user overrides these so an env change is not silently ignored.
    println!("cargo:rerun-if-env-changed=AIRTIER_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=AIRTIER_VCVARS64");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR unset"));
    let obj_path = out_dir.join("airtier_cuda.obj");
    let lib_path = out_dir.join("airtier_cuda.lib");

    // Target architecture(s). AIRTIER_CUDA_ARCH may name a single arch ("sm_86") or a
    // comma-separated list for a fatbin ("sm_86,sm_90"). Defaults to sm_86 (Ampere, e.g. the
    // RTX 30-series); override it for newer/older GPUs instead of editing this file.
    let arches: Vec<String> = std::env::var("AIRTIER_CUDA_ARCH")
        .unwrap_or_else(|_| "sm_86".to_string())
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let arches: Vec<String> = if arches.is_empty() {
        vec!["sm_86".to_string()]
    } else {
        arches
    };
    // One -gencode per requested arch so a single nvcc invocation builds a fatbin.
    let gencode_flags: Vec<String> = arches
        .iter()
        .map(|a| {
            let sm = a.trim_start_matches("sm_").trim_start_matches("compute_");
            format!("-gencode=arch=compute_{sm},code=sm_{sm}")
        })
        .collect();

    let cu_path = "cuda/kernels.cu";

    // On Windows, nvcc needs the MSVC host compiler, which is only on PATH after calling
    // vcvars64.bat. Locate that script robustly instead of assuming one VS edition/path.
    #[cfg(target_os = "windows")]
    let status = {
        let vcvars = find_vcvars64();
        let bat_path = out_dir.join("build_cuda.bat");
        let mut bat = String::from("@echo off\r\n");
        if let Some(vc) = &vcvars {
            bat.push_str(&format!("call \"{}\" >nul\r\n", vc.display()));
        }
        bat.push_str(&format!(
            "nvcc -O3 {} -c \"{cu_path}\" -o \"{}\"\r\n",
            gencode_flags.join(" "),
            obj_path.display()
        ));
        bat.push_str("if errorlevel 1 exit /b %errorlevel%\r\n");
        bat.push_str(&format!(
            "lib /NOLOGO /OUT:\"{}\" \"{}\"\r\n",
            lib_path.display(),
            obj_path.display()
        ));
        std::fs::write(&bat_path, bat).expect("failed to write build_cuda.bat");
        Command::new("cmd").arg("/C").arg(&bat_path).status()
    };

    #[cfg(not(target_os = "windows"))]
    let status = {
        let lib_unix = out_dir.join("libairtier_cuda.a");
        let mut nvcc = Command::new("nvcc");
        nvcc.arg("-O3");
        for flag in &gencode_flags {
            nvcc.arg(flag);
        }
        let ok = nvcc
            .args(["-c", cu_path, "-o"])
            .arg(obj_path.to_string_lossy().as_ref())
            .status()
            .expect("failed to invoke nvcc");
        assert!(ok.success(), "nvcc compilation failed");
        Command::new("ar")
            .args(["rcs", &lib_unix.to_string_lossy(), &obj_path.to_string_lossy()])
            .status()
    };

    let status = status.expect("failed to run CUDA build command");
    assert!(
        status.success(),
        "CUDA kernel build failed (is the CUDA toolkit installed? set AIRTIER_CUDA_ARCH / CUDA_PATH / AIRTIER_VCVARS64 as needed)"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=airtier_cuda");

    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        #[cfg(target_os = "windows")]
        println!("cargo:rustc-link-search=native={cuda_path}\\lib\\x64");
        #[cfg(not(target_os = "windows"))]
        println!("cargo:rustc-link-search=native={cuda_path}/lib64");
    }
    println!("cargo:rustc-link-lib=cudart");
}

/// Locate `vcvars64.bat` so nvcc can find the MSVC host compiler on Windows.
///
/// Order: an explicit `AIRTIER_VCVARS64` override, then `vswhere` (the standard Visual Studio
/// locator, which finds any edition/install path), then a short list of common install locations.
/// Returns `None` only if nothing is found — in that case the build proceeds without the call and
/// relies on `cl.exe` already being on PATH (e.g. inside a developer prompt).
#[cfg(all(target_os = "windows", feature = "cuda"))]
fn find_vcvars64() -> Option<std::path::PathBuf> {
    use std::path::{Path, PathBuf};

    // 1. Explicit override wins.
    if let Ok(p) = std::env::var("AIRTIER_VCVARS64") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }

    // 2. vswhere — prefer PATH, then the standard installer location.
    let vswhere_candidates = [
        "vswhere".to_string(),
        r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe".to_string(),
    ];
    for vw in &vswhere_candidates {
        let out = std::process::Command::new(vw)
            .args([
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ])
            .output();
        if let Ok(out) = out {
            if out.status.success() {
                let install = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !install.is_empty() {
                    let candidate = Path::new(&install).join(r"VC\Auxiliary\Build\vcvars64.bat");
                    if candidate.is_file() {
                        return Some(candidate);
                    }
                }
            }
        }
    }

    // 3. Common install locations as a last resort.
    let common = [
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Preview\VC\Auxiliary\Build\vcvars64.bat",
    ];
    common
        .iter()
        .map(|p| PathBuf::from(p))
        .find(|p| p.is_file())
}