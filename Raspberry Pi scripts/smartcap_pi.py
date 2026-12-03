#!/usr/bin/env python3
"""
Smart Cap unified Raspberry Pi service.
Runs camera streaming (TCP/5000), cancellable audio playback (TCP/6000),
and Soundcore Q20i Play/Pause mode switching to Acer (TCP/6001).
"""
import socket
import struct
import subprocess
import threading
import time

import cv2

try:
    from evdev import InputDevice, list_devices, ecodes
except ImportError:
    InputDevice = list_devices = ecodes = None

# -------------------------- USER CONFIGURATION --------------------------
ACER_IP = "10.231.169.66"       # Update if Acer's Wi-Fi IP changes
CAMERA_PORT = 5000
AUDIO_PORT = 6000
ACER_MODE_PORT = 6001

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 20
JPEG_QUALITY = 68

HEADPHONE_NAME_MATCH = "soundcore Q20i"
# -----------------------------------------------------------------------

stop_event = threading.Event()
camera_client_lock = threading.Lock()
playback_lock = threading.RLock()
active_player = None
current_mode = "OBJECT"


def stop_playback():
    global active_player
    with playback_lock:
        proc = active_player
        active_player = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.7)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except OSError:
                pass


def camera_service():
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    if not camera.isOpened():
        print("[CAMERA] ERROR: Cannot open camera index", CAMERA_INDEX)
        return
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print("[CAMERA] Opened:", int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
          "x", int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
          "@", camera.get(cv2.CAP_PROP_FPS), "FPS")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", CAMERA_PORT))
    server.listen(1)
    server.settimeout(1.0)
    print(f"[CAMERA] Streaming service listening on TCP/{CAMERA_PORT}")

    try:
        while not stop_event.is_set():
            try:
                conn, addr = server.accept()
            except socket.timeout:
                continue
            print("[CAMERA] Acer connected:", addr)
            with conn:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(5.0)
                while not stop_event.is_set():
                    ok, frame = camera.read()
                    if not ok:
                        time.sleep(0.02)
                        continue
                    encoded_ok, encoded = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                    )
                    if not encoded_ok:
                        continue
                    payload = encoded.tobytes()
                    try:
                        conn.sendall(struct.pack("!I", len(payload)) + payload)
                    except (OSError, socket.timeout):
                        print("[CAMERA] Acer disconnected.")
                        break
    finally:
        server.close()
        camera.release()
        print("[CAMERA] Service stopped.")


def receive_exact(conn, size):
    data = bytearray()
    while len(data) < size:
        part = conn.recv(min(65536, size - len(data)))
        if not part:
            return None
        data.extend(part)
    return bytes(data)


def handle_audio_client(conn, addr):
    global active_player
    with conn:
        try:
            conn.settimeout(8.0)
            command = conn.recv(1)
            if command == b"C":
                stop_playback()
                try:
                    conn.sendall(b"OK")
                except OSError:
                    pass
                print("[AUDIO] Playback cancelled.")
                return
            if command != b"A":
                conn.sendall(b"ER")
                return
            header = receive_exact(conn, 4)
            if header is None:
                return
            size = struct.unpack("!I", header)[0]
            if size <= 44 or size > 20 * 1024 * 1024:
                conn.sendall(b"ER")
                return
            wav_data = receive_exact(conn, size)
            if wav_data is None:
                conn.sendall(b"ER")
                return

            # A new audio job replaces any previous playback.
            stop_playback()
            audio_path = "/tmp/smartcap_received.wav"
            with open(audio_path, "wb") as f:
                f.write(wav_data)
            with playback_lock:
                proc = subprocess.Popen(
                    ["paplay", audio_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                active_player = proc

            # This handler runs in its own thread. The listening thread remains
            # free to accept a CANCEL connection while paplay is running.
            while proc.poll() is None and not stop_event.is_set():
                time.sleep(0.05)
            with playback_lock:
                if active_player is proc:
                    active_player = None
            try:
                conn.sendall(b"OK" if proc.returncode == 0 else b"ER")
            except OSError:
                pass
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print("[AUDIO] Error:", exc)
            try:
                conn.sendall(b"ER")
            except OSError:
                pass


def audio_service():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", AUDIO_PORT))
    server.listen(8)
    server.settimeout(1.0)
    print(f"[AUDIO] Cancellable audio service listening on TCP/{AUDIO_PORT}")

    try:
        while not stop_event.is_set():
            try:
                conn, addr = server.accept()
            except socket.timeout:
                continue
            threading.Thread(
                target=handle_audio_client, args=(conn, addr), daemon=True
            ).start()
    finally:
        stop_playback()
        server.close()
        print("[AUDIO] Service stopped.")


def send_mode(mode):
    try:
        with socket.create_connection((ACER_IP, ACER_MODE_PORT), timeout=2.0) as sock:
            sock.settimeout(2.0)
            sock.sendall(mode.encode("ascii"))
            return sock.recv(16) == b"OK"
    except OSError as exc:
        print("[BUTTON] Could not reach Acer mode service:", exc)
        return False


def button_service():
    global current_mode
    if InputDevice is None:
        print("[BUTTON] python3-evdev is not installed; button mode switching disabled.")
        return

    device = None
    while not stop_event.is_set() and device is None:
        try:
            for path in list_devices():
                candidate = InputDevice(path)
                if HEADPHONE_NAME_MATCH.lower() in candidate.name.lower():
                    device = candidate
                    break
        except OSError as exc:
            print("[BUTTON] Device scan error:", exc)
        if device is None:
            print("[BUTTON] Waiting for Soundcore Q20i AVRCP input device...")
            time.sleep(3)

    if device is None:
        return
    print("[BUTTON] Monitoring:", device.name)
    print("[BUTTON] Press Play/Pause to switch OBJECT/OCR.")
    try:
        for event in device.read_loop():
            if stop_event.is_set():
                break
            if event.type == ecodes.EV_KEY and event.value == 1:
                if event.code in (ecodes.KEY_PLAYCD, ecodes.KEY_PAUSECD):
                    current_mode = "OCR" if current_mode == "OBJECT" else "OBJECT"
                    print(f"[BUTTON] Switching to {current_mode}")
                    if send_mode(current_mode):
                        print("[BUTTON] Mode change acknowledged by Acer.")
    except (OSError, AttributeError) as exc:
        print("[BUTTON] Monitor stopped:", exc)


def main():
    print("========================================")
    print(" SMART CAP - RASPBERRY PI UNIFIED SERVICE")
    print("========================================")
    threads = [
        threading.Thread(target=camera_service, daemon=True, name="camera"),
        threading.Thread(target=audio_service, daemon=True, name="audio"),
        threading.Thread(target=button_service, daemon=True, name="buttons"),
    ]
    for thread in threads:
        thread.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[SMARTCAP PI] Shutting down...")
    finally:
        stop_event.set()
        stop_playback()
        print("[SMARTCAP PI] Stopped.")


if __name__ == "__main__":
    main()
