//! Minimal raw Linux terminal control (termios, TIOCGWINSZ, non-blocking key poll).
//! Pure std + libc FFI, zero external crates, RAII cleanup on Drop.

use std::io::{self, Write};
use std::os::raw::{c_int, c_uint, c_ulong, c_ushort, c_void};

#[repr(C)]
#[derive(Clone, Copy)]
struct Termios {
    c_iflag: c_uint,
    c_oflag: c_uint,
    c_cflag: c_uint,
    c_lflag: c_uint,
    c_line: u8,
    c_cc: [u8; 32],
    c_ispeed: c_uint,
    c_ospeed: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinSize {
    ws_row: c_ushort,
    ws_col: c_ushort,
    ws_xpixel: c_ushort,
    ws_ypixel: c_ushort,
}

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}

const STDIN_FD: c_int = 0;
const STDOUT_FD: c_int = 1;
const TCSANOW: c_int = 0;
const ICANON: c_uint = 0o000002;
const ECHO: c_uint = 0o000010;
const TIOCGWINSZ: c_ulong = 0x5413;
const POLLIN: i16 = 0x0001;

extern "C" {
    fn tcgetattr(fd: c_int, termios_p: *mut Termios) -> c_int;
    fn tcsetattr(fd: c_int, optional_actions: c_int, termios_p: *const Termios) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
}

pub struct RawTerminal {
    orig: Option<Termios>,
    alt_screen: bool,
}

impl RawTerminal {
    pub fn enter() -> Self {
        let mut t = Termios {
            c_iflag: 0,
            c_oflag: 0,
            c_cflag: 0,
            c_lflag: 0,
            c_line: 0,
            c_cc: [0; 32],
            c_ispeed: 0,
            c_ospeed: 0,
        };
        let orig = unsafe {
            if tcgetattr(STDIN_FD, &mut t) == 0 {
                let saved = t;
                t.c_lflag &= !(ICANON | ECHO);
                let _ = tcsetattr(STDIN_FD, TCSANOW, &t);
                Some(saved)
            } else {
                None
            }
        };
        let mut out = io::stdout();
        // Enter alternate screen, hide cursor, clear screen.
        let _ = out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
        let _ = out.flush();
        Self {
            orig,
            alt_screen: true,
        }
    }

    pub fn size() -> (usize, usize) {
        let mut ws = WinSize::default();
        let ok = unsafe { ioctl(STDOUT_FD, TIOCGWINSZ, &mut ws) == 0 };
        if ok && ws.ws_col >= 40 && ws.ws_row >= 16 {
            (ws.ws_col as usize, ws.ws_row as usize)
        } else {
            (180, 48)
        }
    }

    /// Wait up to `timeout_ms` for a keypress byte on stdin.
    pub fn poll_key(timeout_ms: i32) -> Option<u8> {
        let mut pfd = PollFd {
            fd: STDIN_FD,
            events: POLLIN,
            revents: 0,
        };
        let rc = unsafe { poll(&mut pfd, 1, timeout_ms) };
        if rc > 0 && (pfd.revents & POLLIN) != 0 {
            let mut b = 0u8;
            let n = unsafe { read(STDIN_FD, (&mut b as *mut u8).cast::<c_void>(), 1) };
            if n == 1 {
                return Some(b);
            }
        }
        None
    }
}

impl Drop for RawTerminal {
    fn drop(&mut self) {
        if let Some(orig) = self.orig {
            unsafe {
                let _ = tcsetattr(STDIN_FD, TCSANOW, &orig);
            }
        }
        if self.alt_screen {
            let mut out = io::stdout();
            let _ = out.write_all(b"\x1b[0m\x1b[?25h\x1b[?1049l");
            let _ = out.flush();
        }
    }
}
