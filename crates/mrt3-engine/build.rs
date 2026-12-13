fn main() {
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rerun-if-env-changed=LITERT_LIB");
    let lib = std::env::var("LITERT_LIB").expect("source export/env.sh before cargo");
    println!("cargo:rustc-link-search=native={lib}");
    println!("cargo:rustc-link-lib=dylib=LiteRt");
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::create_dir_all(out.join("litert/build_common")).unwrap();
    std::fs::copy(
        "../../vendor/LiteRT/litert/build_common/config/build_config_cpu_only.h",
        out.join("litert/build_common/build_config.h"),
    )
    .unwrap();
    cc::Build::new()
        .include(out)
        .include("../../vendor/LiteRT")
        .file("native/style.cpp")
        .cpp(true)
        .file("native/runner.cpp")
        .std("c++17")
        .compile("mrt3_pjrt");
    println!("cargo:rustc-link-lib=dl");
}
