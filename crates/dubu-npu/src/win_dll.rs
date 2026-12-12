use std::ffi::{CStr, OsStr, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;

const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

unsafe extern "system" {
    fn LoadLibraryExW(lpLibFileName: *const u16, hFile: *mut c_void, dwFlags: u32) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const core::ffi::c_char) -> *mut c_void;
    fn FreeLibrary(hLibModule: *mut c_void) -> i32;
    fn GetLastError() -> u32;
}

pub(crate) struct WinDll {
    handle: *mut c_void,
}

impl WinDll {
    pub(crate) fn open(
        path: &Path,
        fallback_default_search: bool,
    ) -> std::result::Result<Self, u32> {
        let wide: Vec<u16> = OsStr::new(path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is NUL-terminated UTF-16 and flags are standard Windows DLL search flags.
        let mut handle = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                core::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        };
        if handle.is_null() && fallback_default_search {
            // Fallback to default search if LOAD_LIBRARY_SEARCH_* is unsupported for this path.
            // SAFETY: same valid NUL-terminated path.
            handle = unsafe { LoadLibraryExW(wide.as_ptr(), core::ptr::null_mut(), 0) };
        }
        if handle.is_null() {
            return Err(unsafe { GetLastError() });
        }
        Ok(Self { handle })
    }

    pub(crate) fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        // SAFETY: `self.handle` is a valid HMODULE and `name` is a valid CStr.
        let sym = unsafe { GetProcAddress(self.handle, name.as_ptr()) };
        (!sym.is_null()).then_some(sym)
    }
}

impl Drop for WinDll {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was returned non-null by `LoadLibraryExW`.
        unsafe {
            let _ = FreeLibrary(self.handle);
        }
    }
}
