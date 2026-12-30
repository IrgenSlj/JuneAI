use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use june_runtime::rights::{close, is_open, make_folder};

#[test]
fn a_folder_is_open_only_where_every_one_above_lets_others_pass() {
    let top = std::env::temp_dir().join(format!("june-rights-{}", std::process::id()));
    let inner = top.join("a/b");
    make_folder(&inner).unwrap();
    let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!([mode(&top), mode(&inner)], [0o700; 2]);
    let set = |path: &Path, mode| {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    };
    set(&inner, 0o755);
    assert!(!is_open(&inner).unwrap(), "nobody passes the one above");
    close(&inner).unwrap();
    assert_eq!(mode(&inner), 0o700);

    // Every folder above `/tmp` lets others pass.
    let shared = Path::new("/tmp").join(top.file_name().unwrap()).join("x");
    make_folder(&shared).unwrap();
    let above = shared.parent().unwrap();
    assert!(!is_open(&shared).unwrap());
    set(above, 0o711);
    set(&shared, 0o755);
    assert!(is_open(&shared).unwrap());
    close(&shared).unwrap();
    assert!(!is_open(&shared).unwrap());
    for made in [above, &top] {
        let _ = fs::remove_dir_all(made);
    }
}
