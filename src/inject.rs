use crate::config::InjectMethod;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::io::{Seek, SeekFrom, Write};
use std::os::unix::io::AsFd;
use std::time::{SystemTime, UNIX_EPOCH};
use wayland_client::{
    globals::{registry_queue_init, GlobalListContents},
    protocol::{wl_keyboard, wl_registry, wl_seat},
    Connection, Dispatch, QueueHandle,
};

/// Maximum distinct characters mapped into a single transient XKB keymap batch.
/// Keeps XKB keycodes (`9..=208`) safely below the X11/XKB v1 255-keycode ceiling
/// and leaves room for `<LFSH> = 250`.
pub const MAX_UNIQUE_CHARS_PER_BATCH: usize = 200;

/// Minimal client-side bindings for `zwp_virtual_keyboard_unstable_v1`
/// (`zwp_virtual_keyboard_manager_v1` and `zwp_virtual_keyboard_v1`),
/// matching `wlroots` / Wayland wire ABI via `wayland-client 0.31`.
mod virtual_keyboard_v1 {
    #![allow(dead_code, non_camel_case_types, non_upper_case_globals)]

    use std::os::raw::c_char;
    use std::os::unix::io::{BorrowedFd, OwnedFd};
    use std::ptr::null;
    use std::sync::Arc;
    use wayland_client::{
        backend::{
            protocol::{
                same_interface, wl_interface, wl_message, AllowNull, Argument, ArgumentType,
                Interface, Message, MessageDesc,
            },
            smallvec, InvalidId, ObjectData, ObjectId, WeakBackend,
        },
        protocol::{__interfaces::*, wl_seat},
        Connection, Dispatch, DispatchError, Proxy, QueueHandle, Weak,
    };

    struct SyncWrapper<T>(T);
    unsafe impl<T> Sync for SyncWrapper<T> {}

    static TYPES_NULL_4: SyncWrapper<[*const wl_interface; 4]> =
        SyncWrapper([null::<wl_interface>(); 4]);

    static MANAGER_CREATE_TYPES: SyncWrapper<[*const wl_interface; 2]> = SyncWrapper([
        &wl_seat_interface as *const wl_interface,
        &zwp_virtual_keyboard_v1_interface as *const wl_interface,
    ]);

    static MANAGER_REQUESTS: SyncWrapper<[wl_message; 1]> = SyncWrapper([wl_message {
        name: b"create_virtual_keyboard\0".as_ptr() as *const c_char,
        signature: b"on\0".as_ptr() as *const c_char,
        types: MANAGER_CREATE_TYPES.0.as_ptr(),
    }]);

    pub static zwp_virtual_keyboard_manager_v1_interface: wl_interface = wl_interface {
        name: b"zwp_virtual_keyboard_manager_v1\0".as_ptr() as *const c_char,
        version: 1,
        request_count: 1,
        requests: MANAGER_REQUESTS.0.as_ptr(),
        event_count: 0,
        events: null::<wl_message>(),
    };

    static VK_REQUESTS: SyncWrapper<[wl_message; 4]> = SyncWrapper([
        wl_message {
            name: b"keymap\0".as_ptr() as *const c_char,
            signature: b"uhu\0".as_ptr() as *const c_char,
            types: TYPES_NULL_4.0.as_ptr(),
        },
        wl_message {
            name: b"key\0".as_ptr() as *const c_char,
            signature: b"uuu\0".as_ptr() as *const c_char,
            types: TYPES_NULL_4.0.as_ptr(),
        },
        wl_message {
            name: b"modifiers\0".as_ptr() as *const c_char,
            signature: b"uuuu\0".as_ptr() as *const c_char,
            types: TYPES_NULL_4.0.as_ptr(),
        },
        wl_message {
            name: b"destroy\0".as_ptr() as *const c_char,
            signature: b"\0".as_ptr() as *const c_char,
            types: TYPES_NULL_4.0.as_ptr(),
        },
    ]);

    pub static zwp_virtual_keyboard_v1_interface: wl_interface = wl_interface {
        name: b"zwp_virtual_keyboard_v1\0".as_ptr() as *const c_char,
        version: 1,
        request_count: 4,
        requests: VK_REQUESTS.0.as_ptr(),
        event_count: 0,
        events: null::<wl_message>(),
    };

    pub static ZWP_VIRTUAL_KEYBOARD_MANAGER_V1_INTERFACE: Interface = Interface {
        name: "zwp_virtual_keyboard_manager_v1",
        version: 1,
        requests: &[MessageDesc {
            name: "create_virtual_keyboard",
            signature: &[ArgumentType::Object(AllowNull::No), ArgumentType::NewId],
            since: 1,
            is_destructor: false,
            child_interface: Some(&ZWP_VIRTUAL_KEYBOARD_V1_INTERFACE),
            arg_interfaces: &[&WL_SEAT_INTERFACE],
        }],
        events: &[],
        c_ptr: Some(&zwp_virtual_keyboard_manager_v1_interface),
    };

    pub static ZWP_VIRTUAL_KEYBOARD_V1_INTERFACE: Interface = Interface {
        name: "zwp_virtual_keyboard_v1",
        version: 1,
        requests: &[
            MessageDesc {
                name: "keymap",
                signature: &[ArgumentType::Uint, ArgumentType::Fd, ArgumentType::Uint],
                since: 1,
                is_destructor: false,
                child_interface: None,
                arg_interfaces: &[],
            },
            MessageDesc {
                name: "key",
                signature: &[ArgumentType::Uint, ArgumentType::Uint, ArgumentType::Uint],
                since: 1,
                is_destructor: false,
                child_interface: None,
                arg_interfaces: &[],
            },
            MessageDesc {
                name: "modifiers",
                signature: &[
                    ArgumentType::Uint,
                    ArgumentType::Uint,
                    ArgumentType::Uint,
                    ArgumentType::Uint,
                ],
                since: 1,
                is_destructor: false,
                child_interface: None,
                arg_interfaces: &[],
            },
            MessageDesc {
                name: "destroy",
                signature: &[],
                since: 1,
                is_destructor: true,
                child_interface: None,
                arg_interfaces: &[],
            },
        ],
        events: &[],
        c_ptr: Some(&zwp_virtual_keyboard_v1_interface),
    };

    pub mod zwp_virtual_keyboard_manager_v1 {
        use super::*;

        #[derive(Debug)]
        pub enum Request<'a> {
            CreateVirtualKeyboard {
                seat: wl_seat::WlSeat,
            },
            #[doc(hidden)]
            __phantom_lifetime {
                phantom: std::marker::PhantomData<&'a ()>,
                never: std::convert::Infallible,
            },
        }

        #[derive(Debug)]
        pub enum Event {}

        #[derive(Debug, Clone)]
        pub struct ZwpVirtualKeyboardManagerV1 {
            id: ObjectId,
            version: u32,
            data: Option<Arc<dyn ObjectData>>,
            backend: WeakBackend,
        }

        impl PartialEq for ZwpVirtualKeyboardManagerV1 {
            fn eq(&self, other: &Self) -> bool {
                self.id == other.id
            }
        }
        impl Eq for ZwpVirtualKeyboardManagerV1 {}
        impl PartialEq<Weak<ZwpVirtualKeyboardManagerV1>> for ZwpVirtualKeyboardManagerV1 {
            fn eq(&self, other: &Weak<ZwpVirtualKeyboardManagerV1>) -> bool {
                self.id == other.id()
            }
        }
        impl std::borrow::Borrow<ObjectId> for ZwpVirtualKeyboardManagerV1 {
            fn borrow(&self) -> &ObjectId {
                &self.id
            }
        }
        impl std::hash::Hash for ZwpVirtualKeyboardManagerV1 {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                self.id.hash(state);
            }
        }

        impl Proxy for ZwpVirtualKeyboardManagerV1 {
            type Request<'request> = Request<'request>;
            type Event = Event;

            #[inline]
            fn interface() -> &'static Interface {
                &ZWP_VIRTUAL_KEYBOARD_MANAGER_V1_INTERFACE
            }

            #[inline]
            fn id(&self) -> ObjectId {
                self.id.clone()
            }

            #[inline]
            fn version(&self) -> u32 {
                self.version
            }

            #[inline]
            fn data<U: Send + Sync + 'static>(&self) -> Option<&U> {
                self.data
                    .as_ref()
                    .and_then(|arc| arc.data_as_any().downcast_ref::<U>())
            }

            fn object_data(&self) -> Option<&Arc<dyn ObjectData>> {
                self.data.as_ref()
            }

            fn backend(&self) -> &WeakBackend {
                &self.backend
            }

            fn send_request(&self, req: Self::Request<'_>) -> Result<(), InvalidId> {
                let conn = Connection::from_backend(self.backend.upgrade().ok_or(InvalidId)?);
                let id = conn.send_request(self, req, None)?;
                debug_assert!(id.is_null());
                Ok(())
            }

            fn send_constructor<I: Proxy>(
                &self,
                req: Self::Request<'_>,
                data: Arc<dyn ObjectData>,
            ) -> Result<I, InvalidId> {
                let conn = Connection::from_backend(self.backend.upgrade().ok_or(InvalidId)?);
                let id = conn.send_request(self, req, Some(data))?;
                Proxy::from_id(&conn, id)
            }

            #[inline]
            fn from_id(conn: &Connection, id: ObjectId) -> Result<Self, InvalidId> {
                if !same_interface(id.interface(), Self::interface()) && !id.is_null() {
                    return Err(InvalidId);
                }
                let version = conn
                    .object_info(id.clone())
                    .map(|info| info.version)
                    .unwrap_or(0);
                let data = conn.get_object_data(id.clone()).ok();
                let backend = conn.backend().downgrade();
                Ok(Self {
                    id,
                    data,
                    version,
                    backend,
                })
            }

            #[inline]
            fn inert(backend: WeakBackend) -> Self {
                Self {
                    id: ObjectId::null(),
                    data: None,
                    version: 0,
                    backend,
                }
            }

            fn parse_event(
                _conn: &Connection,
                msg: Message<ObjectId, OwnedFd>,
            ) -> Result<(Self, Self::Event), DispatchError> {
                Err(DispatchError::BadMessage {
                    sender_id: msg.sender_id,
                    interface: Self::interface().name,
                    opcode: msg.opcode,
                })
            }

            fn write_request<'a>(
                &self,
                conn: &Connection,
                msg: Self::Request<'a>,
            ) -> Result<(Message<ObjectId, BorrowedFd<'a>>, Option<(&'static Interface, u32)>), InvalidId>
            {
                match msg {
                    Request::CreateVirtualKeyboard { seat } => {
                        let my_info = conn.object_info(self.id())?;
                        let child_spec = Some((
                            super::zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1::interface(),
                            my_info.version,
                        ));
                        let mut args = smallvec::SmallVec::new();
                        args.push(Argument::Object(Proxy::id(&seat)));
                        args.push(Argument::NewId(ObjectId::null()));
                        Ok((
                            Message {
                                sender_id: self.id.clone(),
                                opcode: 0,
                                args,
                            },
                            child_spec,
                        ))
                    }
                    Request::__phantom_lifetime { never, .. } => match never {},
                }
            }
        }

        impl ZwpVirtualKeyboardManagerV1 {
            pub fn create_virtual_keyboard<
                U: Send + Sync + 'static,
                D: Dispatch<super::zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1, U> + 'static,
            >(
                &self,
                seat: &wl_seat::WlSeat,
                qh: &QueueHandle<D>,
                udata: U,
            ) -> super::zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1 {
                self.send_constructor(
                    Request::CreateVirtualKeyboard { seat: seat.clone() },
                    qh.make_data::<super::zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1, U>(udata),
                )
                .unwrap_or_else(|_| Proxy::inert(self.backend.clone()))
            }
        }
    }

    pub mod zwp_virtual_keyboard_v1 {
        use super::*;

        #[derive(Debug)]
        pub enum Request<'a> {
            Keymap {
                format: u32,
                fd: BorrowedFd<'a>,
                size: u32,
            },
            Key {
                time: u32,
                key: u32,
                state: u32,
            },
            Modifiers {
                mods_depressed: u32,
                mods_latched: u32,
                mods_locked: u32,
                group: u32,
            },
            Destroy,
        }

        #[derive(Debug)]
        pub enum Event {}

        #[derive(Debug, Clone)]
        pub struct ZwpVirtualKeyboardV1 {
            id: ObjectId,
            version: u32,
            data: Option<Arc<dyn ObjectData>>,
            backend: WeakBackend,
        }

        impl PartialEq for ZwpVirtualKeyboardV1 {
            fn eq(&self, other: &Self) -> bool {
                self.id == other.id
            }
        }
        impl Eq for ZwpVirtualKeyboardV1 {}
        impl PartialEq<Weak<ZwpVirtualKeyboardV1>> for ZwpVirtualKeyboardV1 {
            fn eq(&self, other: &Weak<ZwpVirtualKeyboardV1>) -> bool {
                self.id == other.id()
            }
        }
        impl std::borrow::Borrow<ObjectId> for ZwpVirtualKeyboardV1 {
            fn borrow(&self) -> &ObjectId {
                &self.id
            }
        }
        impl std::hash::Hash for ZwpVirtualKeyboardV1 {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                self.id.hash(state);
            }
        }

        impl Proxy for ZwpVirtualKeyboardV1 {
            type Request<'request> = Request<'request>;
            type Event = Event;

            #[inline]
            fn interface() -> &'static Interface {
                &ZWP_VIRTUAL_KEYBOARD_V1_INTERFACE
            }

            #[inline]
            fn id(&self) -> ObjectId {
                self.id.clone()
            }

            #[inline]
            fn version(&self) -> u32 {
                self.version
            }

            #[inline]
            fn data<U: Send + Sync + 'static>(&self) -> Option<&U> {
                self.data
                    .as_ref()
                    .and_then(|arc| arc.data_as_any().downcast_ref::<U>())
            }

            fn object_data(&self) -> Option<&Arc<dyn ObjectData>> {
                self.data.as_ref()
            }

            fn backend(&self) -> &WeakBackend {
                &self.backend
            }

            fn send_request(&self, req: Self::Request<'_>) -> Result<(), InvalidId> {
                let conn = Connection::from_backend(self.backend.upgrade().ok_or(InvalidId)?);
                let id = conn.send_request(self, req, None)?;
                debug_assert!(id.is_null());
                Ok(())
            }

            fn send_constructor<I: Proxy>(
                &self,
                req: Self::Request<'_>,
                data: Arc<dyn ObjectData>,
            ) -> Result<I, InvalidId> {
                let conn = Connection::from_backend(self.backend.upgrade().ok_or(InvalidId)?);
                let id = conn.send_request(self, req, Some(data))?;
                Proxy::from_id(&conn, id)
            }

            #[inline]
            fn from_id(conn: &Connection, id: ObjectId) -> Result<Self, InvalidId> {
                if !same_interface(id.interface(), Self::interface()) && !id.is_null() {
                    return Err(InvalidId);
                }
                let version = conn
                    .object_info(id.clone())
                    .map(|info| info.version)
                    .unwrap_or(0);
                let data = conn.get_object_data(id.clone()).ok();
                let backend = conn.backend().downgrade();
                Ok(Self {
                    id,
                    data,
                    version,
                    backend,
                })
            }

            #[inline]
            fn inert(backend: WeakBackend) -> Self {
                Self {
                    id: ObjectId::null(),
                    data: None,
                    version: 0,
                    backend,
                }
            }

            fn parse_event(
                _conn: &Connection,
                msg: Message<ObjectId, OwnedFd>,
            ) -> Result<(Self, Self::Event), DispatchError> {
                Err(DispatchError::BadMessage {
                    sender_id: msg.sender_id,
                    interface: Self::interface().name,
                    opcode: msg.opcode,
                })
            }

            fn write_request<'a>(
                &self,
                _conn: &Connection,
                msg: Self::Request<'a>,
            ) -> Result<(Message<ObjectId, BorrowedFd<'a>>, Option<(&'static Interface, u32)>), InvalidId>
            {
                match msg {
                    Request::Keymap { format, fd, size } => {
                        let mut args = smallvec::SmallVec::new();
                        args.push(Argument::Uint(format));
                        args.push(Argument::Fd(fd));
                        args.push(Argument::Uint(size));
                        Ok((
                            Message {
                                sender_id: self.id.clone(),
                                opcode: 0,
                                args,
                            },
                            None,
                        ))
                    }
                    Request::Key { time, key, state } => {
                        let mut args = smallvec::SmallVec::new();
                        args.push(Argument::Uint(time));
                        args.push(Argument::Uint(key));
                        args.push(Argument::Uint(state));
                        Ok((
                            Message {
                                sender_id: self.id.clone(),
                                opcode: 1,
                                args,
                            },
                            None,
                        ))
                    }
                    Request::Modifiers {
                        mods_depressed,
                        mods_latched,
                        mods_locked,
                        group,
                    } => {
                        let mut args = smallvec::SmallVec::new();
                        args.push(Argument::Uint(mods_depressed));
                        args.push(Argument::Uint(mods_latched));
                        args.push(Argument::Uint(mods_locked));
                        args.push(Argument::Uint(group));
                        Ok((
                            Message {
                                sender_id: self.id.clone(),
                                opcode: 2,
                                args,
                            },
                            None,
                        ))
                    }
                    Request::Destroy => Ok((
                        Message {
                            sender_id: self.id.clone(),
                            opcode: 3,
                            args: smallvec::SmallVec::new(),
                        },
                        None,
                    )),
                }
            }
        }

        impl ZwpVirtualKeyboardV1 {
            pub fn keymap(&self, format: u32, fd: BorrowedFd<'_>, size: u32) {
                let _ = self.send_request(Request::Keymap { format, fd, size });
            }

            pub fn key(&self, time: u32, key: u32, state: u32) {
                let _ = self.send_request(Request::Key { time, key, state });
            }

            pub fn modifiers(
                &self,
                mods_depressed: u32,
                mods_latched: u32,
                mods_locked: u32,
                group: u32,
            ) {
                let _ = self.send_request(Request::Modifiers {
                    mods_depressed,
                    mods_latched,
                    mods_locked,
                    group,
                });
            }

            pub fn destroy(&self) {
                let _ = self.send_request(Request::Destroy);
            }
        }
    }
}

use virtual_keyboard_v1::{
    zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1,
    zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
};

struct VkDispatchState;

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for VkDispatchState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_registry::WlRegistry,
        _event: wl_registry::Event,
        _data: &GlobalListContents,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for VkDispatchState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_seat::WlSeat,
        _event: wl_seat::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpVirtualKeyboardManagerV1, ()> for VkDispatchState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpVirtualKeyboardManagerV1,
        _event: virtual_keyboard_v1::zwp_virtual_keyboard_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpVirtualKeyboardV1, ()> for VkDispatchState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpVirtualKeyboardV1,
        _event: virtual_keyboard_v1::zwp_virtual_keyboard_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

/// Returns `true` if `app_id` matches a known terminal emulator whose paste shortcut is
/// `Ctrl+Shift+V` rather than `Ctrl+V`.
pub fn is_terminal_app(app_id: Option<&str>) -> bool {
    let Some(raw) = app_id else {
        return false;
    };
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }

    for needle in [
        "alacritty",
        "kitty",
        "ghostty",
        "wezterm",
        "konsole",
        "gnome-terminal",
    ] {
        if lower.contains(needle) {
            return true;
        }
    }

    if lower == "foot" || lower == "footclient" {
        return true;
    }

    lower
        .split(['.', '-', '_', '/'])
        .any(|seg| seg == "foot" || seg == "footclient" || seg == "rio")
}

fn xkb_keysym_for_char(ch: char) -> String {
    match ch {
        '\n' => "Return".to_string(),
        '\t' => "Tab".to_string(),
        ' ' => "space".to_string(),
        other => format!("U{:04X}", other as u32),
    }
}

/// Generates a shift-immune transient XKB v1 keymap for up to 200 distinct Unicode characters,
/// returning `(xkb_keymap_text, char_to_evdev_keycode)`.
///
/// Every character key (`<K001>`, `<K002>`, …) uses `type[Group1] = "TWO_LEVEL"` with the
/// **exact same keysym** on both Level 1 (Base) and Level 2 (Shift). Even if the user is still
/// releasing physical `Shift` from `Shift + XF86Launch1`, dictated characters never get shifted.
pub fn build_unicode_xkb_keymap(unique_chars: &[char]) -> (String, HashMap<char, u32>) {
    let mut char_to_evdev = HashMap::with_capacity(unique_chars.len());
    let mut keycode_lines = String::new();
    let mut symbol_lines = String::new();

    for (idx, &ch) in unique_chars
        .iter()
        .take(MAX_UNIQUE_CHARS_PER_BATCH)
        .enumerate()
    {
        let xkb_code = (9 + idx) as u32;
        let evdev_code = xkb_code - 8;
        let key_name = format!("<K{:03}>", idx + 1);
        let sym = xkb_keysym_for_char(ch);

        keycode_lines.push_str(&format!("        {key_name} = {xkb_code};\n"));
        symbol_lines.push_str(&format!(
            "        key {key_name} {{ type[Group1] = \"TWO_LEVEL\", symbols[Group1] = [ {sym}, {sym} ] }};\n"
        ));
        char_to_evdev.insert(ch, evdev_code);
    }

    let keymap = format!(
        "xkb_keymap {{\n\
    xkb_keycodes \"denrei\" {{\n\
        minimum = 8;\n\
        maximum = 255;\n\
        <LFSH> = 250;\n\
{keycode_lines}\
    }};\n\
    xkb_types \"denrei\" {{\n\
        type \"ONE_LEVEL\" {{\n\
            modifiers = none;\n\
            level_name[Level1] = \"Any\";\n\
        }};\n\
        type \"TWO_LEVEL\" {{\n\
            modifiers = Shift;\n\
            map[Shift] = Level2;\n\
            level_name[Level1] = \"Base\";\n\
            level_name[Level2] = \"Shift\";\n\
        }};\n\
    }};\n\
    xkb_compatibility \"denrei\" {{\n\
        interpret Any+AnyOf(all) {{\n\
            action = SetMods(modifiers=modMapMods,clearLocks);\n\
        }};\n\
    }};\n\
    xkb_symbols \"denrei\" {{\n\
        name[Group1] = \"Unicode\";\n\
        key <LFSH> {{ [ Shift_L ] }};\n\
        modifier_map Shift {{ <LFSH> }};\n\
{symbol_lines}\
    }};\n\
}};\n"
    );

    (keymap, char_to_evdev)
}

/// Splits `text` into sequential batches where each batch contains at most `max_unique`
/// distinct Unicode scalar values.
pub fn split_into_char_batches(text: &str, max_unique: usize) -> Vec<(String, Vec<char>)> {
    let limit = max_unique.clamp(1, MAX_UNIQUE_CHARS_PER_BATCH);
    let mut batches = Vec::new();
    let mut current_chunk = String::new();
    let mut unique = Vec::new();

    for ch in text.chars() {
        let is_known = unique.contains(&ch);
        if !is_known && unique.len() >= limit {
            batches.push((
                std::mem::take(&mut current_chunk),
                std::mem::take(&mut unique),
            ));
        }
        if !unique.contains(&ch) {
            unique.push(ch);
        }
        current_chunk.push(ch);
    }

    if !current_chunk.is_empty() {
        batches.push((current_chunk, unique));
    }

    batches
}

/// Injects `text` into the focused Wayland application using the configured method.
pub fn inject_text(
    text: &str,
    method: InjectMethod,
    target_app_id: Option<&str>,
    trailing_space: bool,
) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }

    let final_text = if trailing_space && !text.ends_with(' ') {
        format!("{text} ")
    } else {
        text.to_string()
    };

    match method {
        InjectMethod::Clipboard => crate::context::copy_to_clipboard(&final_text),
        InjectMethod::Type => type_via_virtual_keyboard(&final_text),
        InjectMethod::Paste => {
            crate::context::copy_to_clipboard(&final_text)?;
            paste_via_virtual_keyboard(is_terminal_app(target_app_id))
        }
    }
}

fn current_timestamp_ms() -> u32 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_millis() & 0xFFFF_FFFF) as u32)
        .unwrap_or(1)
}

fn upload_xkb_keymap(vk: &ZwpVirtualKeyboardV1, keymap_text: &str) -> Result<std::fs::File> {
    let mut file = tempfile::tempfile().context("failed creating temporary XKB keymap file")?;
    file.write_all(keymap_text.as_bytes())?;
    file.write_all(b"\0")?;
    file.flush()?;
    file.seek(SeekFrom::Start(0))?;

    let size_with_nul = (keymap_text.len() + 1) as u32;
    vk.keymap(
        wl_keyboard::KeymapFormat::XkbV1 as u32,
        file.as_fd(),
        size_with_nul,
    );
    Ok(file)
}

fn connect_virtual_keyboard() -> Result<(
    Connection,
    wayland_client::EventQueue<VkDispatchState>,
    VkDispatchState,
    ZwpVirtualKeyboardV1,
)> {
    let conn = Connection::connect_to_env()
        .context("failed connecting to Wayland display for virtual keyboard injection")?;
    let (globals, event_queue) =
        registry_queue_init::<VkDispatchState>(&conn).context("failed reading Wayland globals")?;
    let qh = event_queue.handle();

    let seat: wl_seat::WlSeat = globals
        .bind(&qh, 1..=9, ())
        .context("Wayland compositor did not advertise wl_seat")?;
    let manager: ZwpVirtualKeyboardManagerV1 = globals
        .bind(&qh, 1..=1, ())
        .context("Wayland compositor does not support zwp_virtual_keyboard_manager_v1")?;

    let vk = manager.create_virtual_keyboard(&seat, &qh, ());
    Ok((conn, event_queue, VkDispatchState, vk))
}

fn type_via_virtual_keyboard(text: &str) -> Result<()> {
    let (_conn, mut event_queue, mut state, vk) = connect_virtual_keyboard()?;
    let batches = split_into_char_batches(text, MAX_UNIQUE_CHARS_PER_BATCH);

    let mut t = current_timestamp_ms();
    for (chunk, unique_chars) in batches {
        let (keymap_str, char_map) = build_unicode_xkb_keymap(&unique_chars);
        let _keymap_file = upload_xkb_keymap(&vk, &keymap_str)?;
        vk.modifiers(0, 0, 0, 0);
        event_queue
            .roundtrip(&mut state)
            .context("Wayland roundtrip failed after uploading virtual keyboard keymap")?;

        for ch in chunk.chars() {
            if let Some(&evdev_code) = char_map.get(&ch) {
                t = t.wrapping_add(1);
                vk.key(t, evdev_code, wl_keyboard::KeyState::Pressed as u32);
                t = t.wrapping_add(1);
                vk.key(t, evdev_code, wl_keyboard::KeyState::Released as u32);
            }
        }

        event_queue
            .roundtrip(&mut state)
            .context("Wayland roundtrip failed while flushing virtual keyboard batch")?;
    }

    vk.destroy();
    if let Err(err) = event_queue.roundtrip(&mut state) {
        bail!("Wayland roundtrip failed finalizing virtual keyboard: {err}");
    }
    Ok(())
}

fn build_paste_xkb_keymap() -> &'static str {
    "xkb_keymap {\n\
    xkb_keycodes \"denrei_paste\" {\n\
        minimum = 8;\n\
        maximum = 255;\n\
        <LCTL> = 37;\n\
        <LFSH> = 50;\n\
        <AB04> = 55;\n\
    };\n\
    xkb_types \"denrei_paste\" {\n\
        type \"ONE_LEVEL\" {\n\
            modifiers = none;\n\
            level_name[Level1] = \"Any\";\n\
        };\n\
        type \"TWO_LEVEL\" {\n\
            modifiers = Shift;\n\
            map[Shift] = Level2;\n\
            level_name[Level1] = \"Base\";\n\
            level_name[Level2] = \"Shift\";\n\
        };\n\
    };\n\
    xkb_compatibility \"denrei_paste\" {\n\
        interpret Any+AnyOf(all) {\n\
            action = SetMods(modifiers=modMapMods,clearLocks);\n\
        };\n\
    };\n\
    xkb_symbols \"denrei_paste\" {\n\
        name[Group1] = \"Paste\";\n\
        key <LCTL> { [ Control_L ] };\n\
        key <LFSH> { [ Shift_L ] };\n\
        key <AB04> { type[Group1] = \"TWO_LEVEL\", symbols[Group1] = [ v, V ] };\n\
        modifier_map Control { <LCTL> };\n\
        modifier_map Shift { <LFSH> };\n\
    };\n\
};\n"
}

fn paste_via_virtual_keyboard(use_ctrl_shift_v: bool) -> Result<()> {
    const EVDEV_LEFTCTRL: u32 = 29; // XKB 37 - 8
    const EVDEV_LEFTSHIFT: u32 = 42; // XKB 50 - 8
    const EVDEV_V: u32 = 47; // XKB 55 - 8
    const MOD_SHIFT: u32 = 1 << 0;
    const MOD_CTRL: u32 = 1 << 2;

    let (_conn, mut event_queue, mut state, vk) = connect_virtual_keyboard()?;
    let _keymap_file = upload_xkb_keymap(&vk, build_paste_xkb_keymap())?;
    vk.modifiers(0, 0, 0, 0);
    event_queue
        .roundtrip(&mut state)
        .context("Wayland roundtrip failed after uploading paste keymap")?;

    let mut t = current_timestamp_ms();

    t = t.wrapping_add(1);
    vk.key(t, EVDEV_LEFTCTRL, wl_keyboard::KeyState::Pressed as u32);
    vk.modifiers(MOD_CTRL, 0, 0, 0);

    if use_ctrl_shift_v {
        t = t.wrapping_add(1);
        vk.key(t, EVDEV_LEFTSHIFT, wl_keyboard::KeyState::Pressed as u32);
        vk.modifiers(MOD_CTRL | MOD_SHIFT, 0, 0, 0);
    }

    t = t.wrapping_add(1);
    vk.key(t, EVDEV_V, wl_keyboard::KeyState::Pressed as u32);
    t = t.wrapping_add(1);
    vk.key(t, EVDEV_V, wl_keyboard::KeyState::Released as u32);

    if use_ctrl_shift_v {
        t = t.wrapping_add(1);
        vk.key(t, EVDEV_LEFTSHIFT, wl_keyboard::KeyState::Released as u32);
        vk.modifiers(MOD_CTRL, 0, 0, 0);
    }

    t = t.wrapping_add(1);
    vk.key(t, EVDEV_LEFTCTRL, wl_keyboard::KeyState::Released as u32);
    vk.modifiers(0, 0, 0, 0);

    event_queue
        .roundtrip(&mut state)
        .context("Wayland roundtrip failed while sending virtual paste shortcut")?;
    vk.destroy();
    let _ = event_queue.roundtrip(&mut state);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_xkb_keymap_is_dual_level_shift_immune() {
        let chars = ['a', ' ', '\n', '\t', '伝', '令', '—'];
        let (keymap, map) = build_unicode_xkb_keymap(&chars);

        assert!(keymap.contains("[ U0061, U0061 ]"));
        assert!(keymap.contains("[ space, space ]"));
        assert!(keymap.contains("[ Return, Return ]"));
        assert!(keymap.contains("[ Tab, Tab ]"));
        assert!(keymap.contains("[ U4F1D, U4F1D ]"));
        assert!(keymap.contains("[ U4EE4, U4EE4 ]"));
        assert!(keymap.contains("[ U2014, U2014 ]"));

        // Evdev keycodes are XKB keycodes minus 8 (starting at 9 - 8 = 1).
        assert_eq!(map.get(&'a'), Some(&1));
        assert_eq!(map.get(&' '), Some(&2));
        assert_eq!(map.get(&'\n'), Some(&3));
        assert_eq!(map.get(&'\t'), Some(&4));
        assert_eq!(map.get(&'伝'), Some(&5));
        assert_eq!(map.get(&'令'), Some(&6));
        assert_eq!(map.get(&'—'), Some(&7));
    }

    #[test]
    fn splits_large_char_sets_above_200_distinct_codepoints() {
        let text: String = (0u32..245)
            .map(|i| char::from_u32(0x4E00 + i).unwrap())
            .collect();
        let batches = split_into_char_batches(&text, MAX_UNIQUE_CHARS_PER_BATCH);

        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].1.len(), 200);
        assert_eq!(batches[0].0.chars().count(), 200);
        assert_eq!(batches[1].1.len(), 45);
        assert_eq!(batches[1].0.chars().count(), 45);

        let reconstructed: String = batches.iter().map(|(chunk, _)| chunk.as_str()).collect();
        assert_eq!(reconstructed, text);

        // Verify the 200-key batch stays safely below <LFSH> = 250 and XKB max 255.
        let (km, map) = build_unicode_xkb_keymap(&batches[0].1);
        assert!(km.contains("<K200> = 208;"));
        assert_eq!(map.len(), 200);
    }

    #[test]
    fn terminal_app_detection_matches_common_wayland_terminals() {
        for term in [
            Some("Alacritty"),
            Some("foot"),
            Some("footclient"),
            Some("kitty"),
            Some("com.mitchellh.ghostty"),
            Some("org.wezfurlong.wezterm"),
            Some("org.kde.konsole"),
            Some("gnome-terminal-server"),
            Some("rio"),
            Some("com.raphamorim.rio"),
        ] {
            assert!(is_terminal_app(term), "expected {term:?} to be terminal");
        }

        for non_term in [
            None,
            Some(""),
            Some("firefox"),
            Some("chromium"),
            Some("code"),
            Some("android-studio"),
        ] {
            assert!(
                !is_terminal_app(non_term),
                "expected {non_term:?} not to be terminal"
            );
        }
    }
}
