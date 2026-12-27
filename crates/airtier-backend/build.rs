fn main() {
    #[cfg(feature = "cuda")]
    compile_cuda();
}

#[cfg(feature = "cuda")]
fn compile_cuda() {
    use std::path::PathBuf;
    use std::process::Command;

    println!("cargo:rerun-if-changed=cuda/kernels.cu");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR unset"));
    let obj_path = out_dir.join("airtier_cuda.obj");
    let lib_path = out_dir.join("airtier_cuda.lib");

    let arch = std::env::var("AIRTIER_CUDA_ARCH").unwrap_or_else(|_| "sm_86".to_string());
    let cu_path = "cuda/kernels.cu";

    // On Windows, nvcc requires MSVC host compiler (vcvars64.bat).
    #[cfg(target_os = "windows")]
    let status = {
        let vcvars = [
            r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        ]
        .iter()
        .find(|p| std::path::Path::new(p).exists())
        .copied();

        let bat_path = out_dir.join("build_cuda.bat");
        let mut bat = String::from("@echo off\r\n");
        if let Some(vc) = vcvars {
            bat.push_str(&format!("call \"{vc}\" >nul\r\n"));
        }
        bat.push_str(&format!(
            "nvcc -O3 -arch={arch} -c \"{cu_path}\" -o \"{}\"\r\n",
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
        let ok = Command::new("nvcc")
            .args([
                "-O3",
                &format!("-arch={arch}"),
                "-c",
                cu_path,
                "-o",
                &obj_path.to_string_lossy(),
            ])
            .status()
            .expect("failed to invoke nvcc");
        assert!(ok.success(), "nvcc compilation failed");
        Command::new("ar")
            .args(["rcs", &lib_unix.to_string_lossy(), &obj_path.to_string_lossy()])
            .status()
    };

    let status = status.expect("failed to run CUDA build command");
    assert!(status.success(), "CUDA kernel build failed");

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
