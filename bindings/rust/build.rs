fn main() {
    // Link only Layer 0 core (rcre_core.h + librcre_core.a) by default — zero OS frameworks required.
    // To use full CV/ML/AI/Metal APIs, link `rcre` instead of `rcre_core`.
    println!("cargo:rustc-link-search=native=../../lib");
    println!("cargo:rustc-link-lib=static=rcre_core");
    #[cfg(unix)]
    {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}
