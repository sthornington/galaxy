fn main() {
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rerun-if-env-changed=CMAKE_CUDA_ARCHITECTURES");
    let mut config = cmake::Config::new("native");
    config.define("CMAKE_BUILD_TYPE", "Release");
    config.define(
        "CMAKE_CUDA_ARCHITECTURES",
        std::env::var("CMAKE_CUDA_ARCHITECTURES").unwrap_or_else(|_| "native".into()),
    );
    let dst = config.build();
    println!("cargo:rustc-link-search=native={}/lib", dst.display());
    for directory in [
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/sbsa-linux/lib",
    ] {
        if std::path::Path::new(directory).is_dir() {
            println!("cargo:rustc-link-search=native={directory}");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{directory}");
        }
    }
    println!("cargo:rustc-link-lib=static=sim_lab_cuda");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
