//! Builds libresidfp as pylibresidfp pins and patches it, with pylibresidfp's flags, and the
//! C ABI shim over it (`csrc/chip.cpp`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let dest = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &dest);
        } else {
            fs::copy(entry.path(), dest).unwrap();
        }
    }
}

fn configure(template: &Path, out: &Path, vars: &[(&str, &str)]) {
    let mut text = fs::read_to_string(template).unwrap();
    for (k, v) in vars {
        text = text.replace(&format!("@{k}@"), v);
    }
    fs::create_dir_all(out.parent().unwrap()).unwrap();
    fs::write(out, text).unwrap();
}

fn lib_part(configure_ac: &str, part: &str) -> String {
    let key = format!("m4_define([lib_{part}], [");
    let line = configure_ac
        .lines()
        .find(|l| l.starts_with(&key))
        .unwrap_or_else(|| panic!("lib_{part} not found in configure.ac"));
    line[key.len()..].trim_end_matches("])").to_owned()
}

fn sorted(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == ext))
        .collect();
    out.sort();
    out
}

fn sid_source(root: &Path) -> PathBuf {
    let bundled = root.join("pylibresidfp");
    println!("cargo:rerun-if-env-changed=PYLIBRESIDFP_SOURCE");
    if bundled.join("extern/libresidfp/src/SID.cpp").is_file() {
        return bundled;
    }
    let Some(source) = std::env::var_os("PYLIBRESIDFP_SOURCE") else {
        return bundled;
    };
    let source = PathBuf::from(source).canonicalize().unwrap();
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(&source)
            .output()
            .unwrap();
        assert!(out.status.success(), "cannot verify pylibresidfp checkout");
        out.stdout
    };
    assert_eq!(
        git(&["rev-parse", "HEAD"]),
        b"554cfc319f2d8f7bb632d5dcbaa6d4d15bc9a66b\n"
    );
    assert!(
        git(&["status", "--porcelain", "--ignore-submodules=none"]).is_empty(),
        "pylibresidfp and its submodules must be clean"
    );
    source
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let py = sid_source(&root);
    let upstream = py.join("extern/libresidfp");
    if !upstream.join("src/SID.cpp").exists() {
        panic!("pylibresidfp is not checked out: git submodule update --init --recursive");
    }
    println!("cargo:rerun-if-changed=csrc/chip.cpp");
    for path in [
        py.join("patches"),
        upstream.join("src"),
        upstream.join("configure.ac"),
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("libresidfp");
    let _ = fs::remove_dir_all(&out);
    copy_tree(&upstream.join("src"), &out.join("src"));
    for patch in sorted(&py.join("patches"), "patch") {
        let ok = Command::new("patch")
            .args(["-s", "-p1", "-i"])
            .arg(&patch)
            .current_dir(&out)
            .status()
            .expect("the patch tool is required to build libresidfp")
            .success();
        assert!(ok, "patch {} failed", patch.display());
    }

    let ac = fs::read_to_string(upstream.join("configure.ac")).unwrap();
    let (major, minor, level) = (
        lib_part(&ac, "major"),
        lib_part(&ac, "minor"),
        lib_part(&ac, "level"),
    );
    let version = format!("{major}.{minor}.{level}");
    let src = out.join("src");
    let gen = out.join("generated");
    configure(
        &src.join("siddefs-fp.h.in"),
        &gen.join("siddefs-fp.h"),
        &[
            ("RESIDFP_BRANCH_HINTS", "1"),
            ("HAVE_BUILTIN_EXPECT", "1"),
            ("PACKAGE_VERSION", &version),
            ("RESIDFP_INLINING", "1"),
            ("RESIDFP_INLINE", "inline"),
        ],
    );
    configure(
        &src.join("residfp/sidversion.h.in"),
        &gen.join("residfp/sidversion.h"),
        &[
            ("LIB_MAJOR", &major),
            ("LIB_MINOR", &minor),
            ("LIB_LEVEL", &level),
        ],
    );

    let mut files = sorted(&src, "cpp");
    files.extend(
        sorted(&src.join("resample"), "cpp")
            .into_iter()
            .filter(|p| !p.ends_with("test.cpp")),
    );
    files.push(src.join("version.cc"));
    files.push(src.join("residfp/residfp.cpp"));
    files.push(root.join("csrc/chip.cpp"));

    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .opt_level(3)
        .define("NDEBUG", None)
        .flag("-ffast-math")
        .flag("-fno-unsafe-math-optimizations")
        .flag("-ftree-loop-vectorize")
        .include(&gen)
        .include(&src)
        .warnings(false)
        .files(files)
        .compile("residfp");
}
