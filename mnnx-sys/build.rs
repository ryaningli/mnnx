//! Build script that compiles static MNN, the C shim, and bindgen bindings.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

const CORE_CMAKE_OPTIONS: &[(&str, &str)] = &[
    ("MNN_BUILD_SHARED_LIBS", "OFF"),
    ("MNN_SEP_BUILD", "OFF"),
    ("MNN_BUILD_CONVERTER", "OFF"),
    ("MNN_BUILD_TOOLS", "OFF"),
    ("MNN_BUILD_DEMO", "OFF"),
    ("MNN_BUILD_TEST", "OFF"),
    ("MNN_BUILD_OPENCV", "OFF"),
    ("MNN_BUILD_AUDIO", "OFF"),
    ("MNN_BUILD_LLM", "OFF"),
    ("MNN_BUILD_LLM_OMNI", "OFF"),
    ("MNN_PORTABLE_BUILD", "ON"),
    ("MNN_USE_SYSTEM_LIB", "OFF"),
    ("CMAKE_BUILD_TYPE", "Release"),
];

const LLM_CMAKE_OPTIONS: &[(&str, &str)] = &[
    ("MNN_BUILD_LLM", "ON"),
    ("MNN_BUILD_LLM_OMNI", "ON"),
    ("MNN_LLM_BUILD_DEMO", "OFF"),
    ("MNN_LLM_BUILD_TEST", "OFF"),
    ("BUILD_MLS", "OFF"),
    ("LLM_SUPPORT_HTTP_RESOURCE", "OFF"),
    ("MNN_LOW_MEMORY", "ON"),
    ("MNN_SUPPORT_TRANSFORMER_FUSE", "ON"),
];

const LLM_SHIM_SOURCES: &[&str] = &[
    "mnnx_llm_config.cpp",
    "mnnx_llm_tokenizer.cpp",
    "mnnx_llm_media.cpp",
    "mnnx_llm_response.cpp",
    "mnnx_llm_engine.cpp",
    "mnnx_llm_snapshot.cpp",
    "mnnx_llm_var.cpp",
];

const MNN_SOURCE_PATHS: &[&str] = &[
    "CMakeLists.txt",
    "cmake",
    "include",
    "source",
    "express",
    "tools",
    "transformers",
    "schema",
    "codegen",
    "3rd_party",
];

const LLM_INCLUDE_PATHS: &[&str] = &[
    "transformers/llm/engine/include",
    "transformers/llm/engine/src",
    "tools/cv/include",
    "tools/audio/include",
    "3rd_party",
    "3rd_party/flatbuffers/include",
    "source",
    "express",
    "schema/current",
    "codegen",
];

fn main() {
    for variable in [
        "MNN_SRC", "CMAKE", "NUM_JOBS", "CC", "CXX", "CFLAGS", "CXXFLAGS", "HOST", "TARGET",
    ] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=csrc");

    let target = env::var("TARGET").unwrap_or_default();
    for variable in toolchain_env_names(&target) {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    let toolchain = resolve_toolchain(&target);
    if let Some(path) = &toolchain {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by Cargo"),
    );
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let csrc = manifest_dir.join("csrc");
    let mnn_src = resolve_mnn_src(&manifest_dir);
    let llm = env::var_os("CARGO_FEATURE_LLM").is_some();

    generate_bindings(&csrc, &out_dir, llm);
    emit_mnn_rerun(&mnn_src);
    let build_dir = build_mnn(&mnn_src, &out_dir, llm, toolchain.as_deref());
    link_mnn(&build_dir, llm);
    compile_shim(&csrc, &mnn_src, llm);
}

fn toolchain_env_names(target: &str) -> Vec<String> {
    let mut names = vec!["MNN_CMAKE_TOOLCHAIN_FILE".to_owned()];
    if !target.is_empty() {
        names.push(format!("CMAKE_TOOLCHAIN_FILE_{}", target.replace('-', "_")));
        names.push(format!("CMAKE_TOOLCHAIN_FILE_{target}"));
    }
    names.push("TARGET_CMAKE_TOOLCHAIN_FILE".to_owned());
    names.push("CMAKE_TOOLCHAIN_FILE".to_owned());
    names
}

fn resolve_toolchain(target: &str) -> Option<PathBuf> {
    toolchain_env_names(target).into_iter().find_map(|name| {
        env::var_os(name)
            .filter(|value| !value.is_empty())
            .map(|value| {
                let path = PathBuf::from(value);
                if path.is_absolute() {
                    path
                } else {
                    env::current_dir().unwrap_or_default().join(path)
                }
            })
    })
}

fn resolve_mnn_src(manifest_dir: &Path) -> PathBuf {
    let path = match env::var_os("MNN_SRC") {
        Some(value) if !value.is_empty() => {
            let candidate = PathBuf::from(value);
            if candidate.is_absolute() {
                candidate
            } else {
                manifest_dir.join(candidate)
            }
        }
        _ => manifest_dir.join("vendor").join("MNN"),
    };
    let path = fs::canonicalize(&path).unwrap_or(path);
    if !path.join("CMakeLists.txt").is_file() {
        panic!(
            "MNN source tree not found at {}: set MNN_SRC or initialize mnnx-sys/vendor/MNN",
            path.display()
        );
    }
    path
}

fn generate_bindings(csrc: &Path, out_dir: &Path, llm: bool) {
    let header = csrc.join("mnnx_shim.h");
    let mut builder = bindgen::Builder::default()
        .header(header.to_string_lossy())
        .clang_arg("-x")
        .clang_arg("c++")
        .clang_arg("-std=c++17")
        .clang_arg(format!("-I{}", csrc.display()));
    if llm {
        builder = builder.clang_arg("-DMNNX_LLM");
    }
    let bindings = builder
        .allowlist_type("Mnnx.*")
        .allowlist_function("mnnx_.*")
        .allowlist_var("MNNX_.*")
        .prepend_enum_name(false)
        .derive_default(true)
        .derive_debug(true)
        .layout_tests(true)
        .generate()
        .unwrap_or_else(|error| {
            panic!(
                "failed to generate bindings from {}: {error}",
                header.display()
            )
        });
    let output = out_dir.join("bindings.rs");
    bindings.write_to_file(&output).unwrap_or_else(|error| {
        panic!("failed to write bindings to {}: {error}", output.display())
    });
}

fn emit_mnn_rerun(mnn_src: &Path) {
    for relative in MNN_SOURCE_PATHS {
        let path = mnn_src.join(relative);
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn build_mnn(mnn_src: &Path, out_dir: &Path, llm: bool, toolchain: Option<&Path>) -> PathBuf {
    let host = env::var("HOST").unwrap_or_default();
    let target = env::var("TARGET").unwrap_or_default();
    if !host.is_empty() && !target.is_empty() && host != target && toolchain.is_none() {
        panic!(
            "cross-compiling MNN from host {host} to target {target} requires \
             MNN_CMAKE_TOOLCHAIN_FILE or CMAKE_TOOLCHAIN_FILE_{}",
            target.replace('-', "_")
        );
    }

    let mut options: Vec<(&str, &str)> = CORE_CMAKE_OPTIONS.to_vec();
    if llm {
        options.extend_from_slice(LLM_CMAKE_OPTIONS);
    }
    if host != target && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") {
        // MNN's ARM82 assembly requires the FP16 extension; Zig's driver does
        // not propagate `-march` CPU features to assembly inputs, so pass the
        // architecture directly to the assembler.
        options.push(("CMAKE_ASM_FLAGS", "-Wa,-march=armv8.2-a+fp16"));
    }

    let source_key = fnv1a_hex(mnn_src.to_string_lossy().as_bytes());
    let feature_key = if llm { "llm" } else { "core" };
    let tool_key = toolchain_key(toolchain);
    let build_dir = if tool_key.is_empty() {
        out_dir.join(format!("mnn-build-{feature_key}-{source_key}"))
    } else {
        out_dir.join(format!("mnn-build-{feature_key}-{source_key}-{tool_key}"))
    };
    let fingerprint_path = build_dir.join("mnnx_source_fingerprint.txt");
    let fingerprint = mnn_fingerprint(mnn_src, &options, llm, toolchain);
    let up_to_date = fs::read_to_string(&fingerprint_path)
        .map(|stored| stored == fingerprint)
        .unwrap_or(false)
        && find_static_library(&build_dir, "MNN").is_some();
    if up_to_date {
        return build_dir;
    }

    fs::create_dir_all(&build_dir).unwrap_or_else(|error| {
        panic!(
            "failed to create MNN build directory {}: {error}",
            build_dir.display()
        )
    });

    let cmake = env::var_os("CMAKE").unwrap_or_else(|| OsString::from("cmake"));
    let mut configure = Command::new(&cmake);
    configure.arg("-S").arg(mnn_src).arg("-B").arg(&build_dir);
    for (key, value) in &options {
        configure.arg(format!("-D{key}={value}"));
    }
    if let Some(path) = toolchain {
        configure.arg(format!(
            "-DCMAKE_TOOLCHAIN_FILE={}",
            PathBuf::from(path).display()
        ));
    }
    run_command(&mut configure, "MNN CMake configure");

    let mut build = Command::new(&cmake);
    build
        .arg("--build")
        .arg(&build_dir)
        .arg("--target")
        .arg("MNN");
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        build.arg("--config").arg("Release");
    }
    if let Some(jobs) = env::var("NUM_JOBS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .filter(|jobs| *jobs > 0)
    {
        build.arg("--parallel").arg(jobs.to_string());
    } else {
        build.arg("--parallel");
    }
    run_command(&mut build, "MNN CMake build");

    if find_static_library(&build_dir, "MNN").is_none() {
        panic!(
            "MNN build did not produce a static MNN library under {}",
            build_dir.display()
        );
    }
    fs::write(&fingerprint_path, fingerprint).unwrap_or_else(|error| {
        panic!(
            "failed to write MNN fingerprint {}: {error}",
            fingerprint_path.display()
        )
    });
    build_dir
}

fn static_library_candidates(build_dir: &Path, base: &str) -> [PathBuf; 4] {
    [
        build_dir.join(format!("lib{base}.a")),
        build_dir.join(format!("{base}.lib")),
        build_dir.join("Release").join(format!("lib{base}.a")),
        build_dir.join("Release").join(format!("{base}.lib")),
    ]
}

fn find_static_library(build_dir: &Path, base: &str) -> Option<PathBuf> {
    static_library_candidates(build_dir, base)
        .into_iter()
        .find(|path| path.is_file())
}

fn toolchain_key(toolchain: Option<&Path>) -> String {
    let mut parts = Vec::new();
    if let Some(path) = toolchain {
        parts.push(format!("toolchain={}", path.display()));
    }
    for variable in ["CC", "CXX", "CFLAGS", "CXXFLAGS", "CMAKE"] {
        if let Some(value) = env::var_os(variable).filter(|value| !value.is_empty()) {
            parts.push(format!("{variable}={}", value.to_string_lossy()));
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        fnv1a_hex(parts.join("\n").as_bytes())
    }
}

fn run_command(command: &mut Command, description: &str) {
    let status = command
        .status()
        .unwrap_or_else(|error| panic!("failed to run {description}: {error}"));
    if !status.success() {
        panic!("{description} failed with status {status}");
    }
}

fn link_mnn(build_dir: &Path, llm: bool) {
    let mnn = find_static_library(build_dir, "MNN")
        .unwrap_or_else(|| panic!("static MNN library not found under {}", build_dir.display()));
    let mnn_dir = mnn
        .parent()
        .expect("static library path always has a parent");
    println!("cargo:rustc-link-search=native={}", mnn_dir.display());
    if llm {
        if let Some(extension) = find_static_library(build_dir, "llm") {
            if let Some(directory) = extension.parent() {
                println!("cargo:rustc-link-search=native={}", directory.display());
            }
            println!("cargo:rustc-link-lib=static=llm");
        }
    }
    println!("cargo:rustc-link-lib=static=MNN");

    match env::var("CARGO_CFG_TARGET_OS").unwrap_or_default().as_str() {
        "linux" => {
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=m");
        }
        "android" => {
            println!("cargo:rustc-link-lib=dylib=log");
            println!("cargo:rustc-link-lib=dylib=m");
            println!("cargo:rustc-link-lib=dylib=dl");
        }
        _ => {}
    }
}

fn compile_shim(csrc: &Path, mnn_src: &Path, llm: bool) {
    let mut sources = vec![
        csrc.join("mnnx_core_shim.cpp"),
        csrc.join("mnnx_tensor_shim.cpp"),
    ];
    if llm {
        for name in LLM_SHIM_SOURCES {
            sources.push(csrc.join(name));
        }
    }

    let mut build = cc::Build::new();
    build.cpp(true).std("c++17");
    build.include(csrc);
    build.include_external(mnn_src.join("include"));
    if llm {
        for relative in LLM_INCLUDE_PATHS {
            let path = mnn_src.join(relative);
            if path.exists() {
                build.include_external(path);
            }
        }
    }
    for source in &sources {
        build.file(source);
    }
    build.compile("mnnx_shim");
}

fn mnn_fingerprint(
    mnn_src: &Path,
    options: &[(&str, &str)],
    llm: bool,
    toolchain: Option<&Path>,
) -> String {
    let mut hasher = Fnv1a::new();
    hasher.write(mnn_src.to_string_lossy().as_bytes());
    hasher.write(&[u8::from(llm)]);
    if let Some(path) = toolchain {
        hasher.write(b"toolchain:");
        hash_path(path, path.parent().unwrap_or(Path::new(".")), &mut hasher);
    }
    for (key, value) in options {
        hasher.write(key.as_bytes());
        hasher.write(b"=");
        hasher.write(value.as_bytes());
        hasher.write(b";");
    }
    for relative in MNN_SOURCE_PATHS {
        hash_path(&mnn_src.join(relative), mnn_src, &mut hasher);
    }
    format!("{:016x}", hasher.finish())
}

fn hash_path(path: &Path, root: &Path, hasher: &mut Fnv1a) {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(_) => {
            hasher.write(b"missing:");
            hasher.write(path.to_string_lossy().as_bytes());
            return;
        }
    };
    let relative = path.strip_prefix(root).unwrap_or(path);
    hasher.write(relative.to_string_lossy().as_bytes());
    hasher.write(b"|");
    let file_type = metadata.file_type();
    if file_type.is_dir() {
        hasher.write(b"d|");
        if let Ok(read_dir) = fs::read_dir(path) {
            let mut entries: Vec<PathBuf> = read_dir
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .collect();
            entries.sort();
            for entry in entries {
                if entry.file_name().is_some_and(|name| name == ".git") {
                    continue;
                }
                hash_path(&entry, root, hasher);
            }
        }
    } else if file_type.is_symlink() {
        hasher.write(b"l|");
        if let Ok(target) = fs::read_link(path) {
            hasher.write(target.to_string_lossy().as_bytes());
        }
    } else {
        hasher.write(b"f|");
        hasher.write(metadata.len().to_string().as_bytes());
        hasher.write(b"|");
        match fs::File::open(path) {
            Ok(mut file) => {
                let mut buffer = [0_u8; 64 * 1024];
                loop {
                    match file.read(&mut buffer) {
                        Ok(0) => break,
                        Ok(read) => hasher.write(&buffer[..read]),
                        Err(_) => {
                            hasher.write(b"read-error");
                            break;
                        }
                    }
                }
            }
            Err(_) => hasher.write(b"unreadable"),
        }
    }
    hasher.write(b"\n");
}

fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut hasher = Fnv1a::new();
    hasher.write(bytes);
    format!("{:016x}", hasher.finish())
}

struct Fnv1a {
    state: u64,
}

impl Fnv1a {
    fn new() -> Self {
        Self {
            state: 0xcbf2_9ce4_8422_2325,
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.state ^= u64::from(*byte);
            self.state = self.state.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn finish(&self) -> u64 {
        self.state
    }
}
