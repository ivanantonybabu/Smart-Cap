# Smart Cap – Complete Project Documentation

> **Project:** Smart Cap – An AI-Based Assistive Cap  
> **Purpose:** A wearable prototype that captures visual information, detects common objects and selected object colours, recognises printed text, and provides spoken feedback through headphones.

This document describes the final selected architecture and the setup process for both the Acer laptop and Raspberry Pi 5. It intentionally excludes abandoned experiments and alternative implementations.

---

## 1. Project Overview

Smart Cap is an AI-assisted wearable system designed to make selected visual information more accessible to people with visual difficulties.

A Logitech C270 camera mounted on a cap captures the user's surroundings. The Raspberry Pi handles camera capture, communication, and audio playback. The Acer laptop performs the computationally intensive AI tasks:

- **Object Detection Mode:** YOLO detects objects in the camera feed. The system can also identify and announce colours for selected objects.
- **Text Reading Mode:** PaddleOCR recognises printed text from the camera feed. Piper Text-to-Speech (TTS) converts the recognised text into speech.
- **Audio Feedback:** Spoken output is sent to the Raspberry Pi and played through Bluetooth headphones.
- **Mode Switching:** The user switches between modes using the play/pause control on the Soundcore Q20i headphones.

The Pi and laptop communicate over the same Wi-Fi network using TCP sockets. The headphones connect to the Raspberry Pi over Bluetooth.

### 1.1 System Architecture

```text
                 LOGITECH C270 CAMERA
                          |
                          v
                  RASPBERRY PI 5
             Camera capture / streaming
             Audio playback / mode input
                          |
                    Wi-Fi / TCP
                          |
                          v
                   ACER LAPTOP
              +---------------------+
              | Object Detection    |
              | YOLO / Ultralytics  |
              +---------------------+
              | Text Recognition    |
              | PaddleOCR           |
              +---------------------+
              | Speech Generation   |
              | Piper TTS           |
              +---------------------+
                          |
                    Wi-Fi / TCP
                          |
                          v
                  RASPBERRY PI 5
                          |
                     Bluetooth
                          |
                          v
                SOUNDCORE Q20i HEADPHONES
```

**Important:** AI inference is performed on the Acer laptop in this final configuration. The Raspberry Pi is responsible for camera-side operation, communication, and audio output.

---

## 2. Hardware Requirements

| Component | Purpose |
|---|---|
| Raspberry Pi 5 (4 GB) | Camera interface, communication, and audio playback |
| Logitech C270 USB camera | Captures the user's surroundings and printed text |
| Acer Predator Helios Neo 16 laptop | Runs YOLO, PaddleOCR, and Piper TTS |
| Soundcore Q20i Bluetooth headphones | Provides spoken feedback and mode-switch input |
| Portable power supply | Powers the wearable Raspberry Pi setup |
| Wi-Fi network | Connects the Raspberry Pi and Acer laptop |

The laptop used during development has an NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM and 16 GB RAM.

---

## 3. Software Requirements

### Raspberry Pi

- Raspberry Pi 5
- Ubuntu 26.04.1 LTS, 64-bit ARM
- Python 3
- OpenCV-compatible camera support
- Bluetooth and audio support
- Wi-Fi connectivity

### Acer Laptop

- Ubuntu 24.04.5 LTS
- Python 3
- NVIDIA GPU driver and compatible CUDA-enabled PyTorch installation
- OpenCV
- NumPy
- Ultralytics YOLO
- PaddleOCR with a compatible PaddlePaddle installation
- Piper TTS
- Bluetooth is not required on the laptop for the final architecture; the headphones connect to the Pi.

> Package versions, CUDA compatibility, and GPU framework installation commands can change. Install PyTorch and PaddlePaddle versions compatible with the laptop's installed driver/CUDA environment. Do not assume that a CPU-only package provides GPU acceleration.

---

## 4. Repository Structure

The recommended GitHub repository structure is:

```text
Smart-Cap/
│
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
│
├── src/
│   ├── camera_receiver.py
│   ├── live_ocr.py
│   ├── live_yolo.py
│   ├── mode_receiver.py
│   ├── ocr_worker.py
│   └── smartcap_ocr_speech.py
│
├── tests/
│   ├── test_ocr.py
│   ├── test_paddle_ocr.py
│   ├── test_paddle_ocr_stream.py
│   └── assets/
│
├── scripts/
│   └── send_audio_test.py
│
├── docs/
│   ├── DOCUMENTATION.md
│   └── images/
│
└── archive/
```

### 4.1 Important file placement note

The Raspberry Pi-side program used to start the camera, receive mode/audio data, and play audio must also be included in the repository. In the development setup this program has been referred to as `smartcap_pi.py`.

**Before publishing the repository, verify the final working Pi-side script and add it to `src/` (or a clearly named `raspberry_pi/` directory).** It was not present in the laptop-side file listing used to prepare this documentation. Do not substitute an old or experimental script.

The `archive/` directory is for older backup scripts only. They are not used to run the final system.

---

## 5. Network Configuration

The Raspberry Pi and Acer laptop must be connected to the **same local Wi-Fi network**.

The laptop connects to services hosted by the Raspberry Pi using the Pi's IP address. The OCR worker runs locally on the laptop.

### 5.1 Find the Raspberry Pi IP address

On the Raspberry Pi, open a terminal and run:

```bash
hostname -I
```

Identify the IP address assigned by the current Wi-Fi network.

### 5.2 Find the Acer laptop IP address

On the Acer laptop, run:

```bash
hostname -I
```

Use the Wi-Fi interface's address. If multiple addresses are displayed, do not use Docker, loopback, or unrelated virtual-network addresses.

### 5.3 Update the IP address in the laptop program

Open `src/live_yolo.py` and locate the configuration section near the beginning:

```python
PI_IP = "YOUR_PI_IP_ADDRESS"
```

Replace the placeholder with the Raspberry Pi's current Wi-Fi IP address. For example:

```python
PI_IP = "192.168.1.25"
```

The example address is illustrative only. Use the address reported by your own Raspberry Pi.

The current laptop-side program uses these communication settings:

| Purpose | Host | Port |
|---|---|---:|
| Camera stream from Pi | Raspberry Pi IP | 5000 |
| Audio transfer to Pi | Raspberry Pi IP | 6000 |
| Mode/control communication | Raspberry Pi IP | 6001 |
| Local OCR worker | `127.0.0.1` | 6002 |

The OCR worker uses `127.0.0.1:6002` because it communicates with another process on the same laptop. Do not replace this with the Pi's IP address.

### 5.4 Network tips

- Both devices must be connected to the same Wi-Fi network.
- The Pi's IP address can change after reconnecting to a different network or restarting the router. Check it again when connections fail.
- If you use a different port in one program, update the corresponding client and server configuration consistently.
- A firewall must allow the required TCP connections on the machine hosting each service.
- Do not expose these development ports directly to the public internet.

---

## 6. Raspberry Pi Setup

The Raspberry Pi performs camera-side operations and audio playback. It does not run the YOLO or PaddleOCR inference in this final setup.

### 6.1 Prepare the operating system

Install and boot Ubuntu 26.04.1 LTS 64-bit for Raspberry Pi 5.

Complete the initial setup:

1. Configure the username and password.
2. Connect the Pi to the Wi-Fi network that will also be used by the Acer laptop.
3. Enable SSH if you intend to administer the Pi remotely.
4. Update the system:

```bash
sudo apt update
sudo apt upgrade -y
```

5. Confirm the operating system and CPU architecture:

```bash
cat /etc/os-release
uname -m
```

The architecture should report `aarch64`.

### 6.2 Install basic tools

```bash
sudo apt install -y python3 python3-venv python3-pip git
```

Install the camera and audio system dependencies required by the final Pi-side program. The exact packages depend on the imports and playback command used by that script; verify those dependencies before preparing a fresh Pi.

### 6.3 Connect the camera

1. Connect the Logitech C270 to a USB port on the Raspberry Pi.
2. Check whether Linux detects it:

```bash
ls /dev/video*
```

3. If the `v4l2-ctl` utility is installed, inspect the camera:

```bash
v4l2-ctl --list-devices
```

If the command is unavailable, install the relevant V4L2 utilities package before using it.

The camera device is commonly `/dev/video0`, but verify the device name on the actual Pi.

### 6.4 Create the project environment

From the project directory on the Pi:

```bash
python3 -m venv pi-env
source pi-env/bin/activate
```

Install the Python packages required by the actual Pi-side program. Do not install the laptop's complete AI stack on the Pi unless the Pi code explicitly requires it.

### 6.5 Configure Bluetooth headphones

Pair the Soundcore Q20i headphones with the Raspberry Pi.

1. Put the headphones into Bluetooth pairing mode.
2. On the Pi, open the Bluetooth control utility:

```bash
bluetoothctl
```

3. Inside the Bluetooth prompt, run:

```text
power on
agent on
default-agent
scan on
```

4. Wait for the headphones to appear. Identify the device address shown for the Soundcore Q20i.
5. Replace `HEADPHONE_MAC_ADDRESS` below with the address reported by your Pi:

```text
pair HEADPHONE_MAC_ADDRESS
trust HEADPHONE_MAC_ADDRESS
connect HEADPHONE_MAC_ADDRESS
```

6. Stop scanning and exit:

```text
scan off
exit
```

7. Verify the audio output device using the audio tools available on the Pi. Confirm that the headphones are selected as the output device and test playback before starting the complete application.

**Tips:**

- Pair the headphones with the Pi, not the Acer laptop.
- Keep the headphones connected to the Pi during operation.
- If the headphones reconnect to another previously paired device, disconnect them from that device.
- Do not restart PipeWire, WirePlumber, or other audio services while relying on a remote desktop session unless necessary; doing so can interrupt the remote audio/desktop session.
- Confirm that normal audio playback works before debugging the Smart Cap application.

### 6.6 Add and configure the Pi-side application

Place the verified final Raspberry Pi program in the project directory. The program is expected to handle the Pi-side camera, mode/control, and audio communication used by the laptop application.

Before running it, inspect its configuration and make sure:

- The camera device matches the device detected on the Pi.
- The camera server listens on the port expected by the laptop (`5000`).
- The audio receiver listens on the port expected by the laptop (`6000`).
- The mode/control channel uses the port expected by the laptop (`6001`).
- Audio is played through the connected Soundcore Q20i headphones.
- The button/mode-switch logic matches the final implementation.

**Do not assume that these server roles or settings are configured correctly just because the laptop has matching client constants.** Confirm them against the actual final Pi-side source file.

---

## 7. Acer Laptop Setup

The Acer laptop performs object detection, OCR, and speech generation.

### 7.1 Prepare Ubuntu

Update the system:

```bash
sudo apt update
sudo apt upgrade -y
```

Install basic development utilities:

```bash
sudo apt install -y python3 python3-venv python3-pip git
```

Confirm that the NVIDIA GPU is detected:

```bash
nvidia-smi
```

If this command is unavailable or the GPU is not detected, resolve the NVIDIA driver installation before configuring GPU-based inference.

### 7.2 Obtain the project

Clone the GitHub repository:

```bash
git clone https://github.com/ivanantonybabu/Smart-Cap.git
cd Smart-Cap
```

If the repository is private, authenticate with GitHub before cloning.

### 7.3 Create the YOLO environment

Create and activate a dedicated environment:

```bash
python3 -m venv ai-env
source ai-env/bin/activate
```

Install a CUDA-compatible PyTorch build for the installed NVIDIA driver and supported CUDA runtime. Follow the official PyTorch installation selector to choose the correct command.

Verify the installation:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

Install the remaining project dependencies:

```bash
pip install numpy opencv-python ultralytics piper-tts
```

If using the repository requirements file, install its compatible packages after PyTorch has been installed:

```bash
pip install -r requirements.txt
```

Check that Ultralytics can import:

```bash
python -c "from ultralytics import YOLO; print('Ultralytics import successful')"
```

### 7.4 Add the YOLO model

The current `live_yolo.py` configuration refers to:

```python
MODEL_PATH = os.path.expanduser("~/smartcap/yolo11s.pt")
```

This means the program expects the model file at:

```text
~/smartcap/yolo11s.pt
```

Place the required YOLO model at that location, or update `MODEL_PATH` to the actual location of the model.

Do not upload model weights to GitHub unless there is a specific reason and the repository's size and model licensing have been considered.

### 7.5 Create the OCR environment

Open another terminal on the Acer laptop:

```bash
cd ~/Smart-Cap
python3 -m venv ocr-env
source ocr-env/bin/activate
```

Install a PaddlePaddle build compatible with the laptop's GPU environment. Use the official PaddlePaddle installation instructions to select the correct GPU package for the installed system.

Then install PaddleOCR:

```bash
pip install paddleocr
```

If the repository's requirements file has not already been installed in this environment, install the common project dependencies as needed:

```bash
pip install numpy opencv-python
```

Verify PaddleOCR:

```bash
python -c "from paddleocr import PaddleOCR; print('PaddleOCR import successful')"
```

The OCR worker initialises PaddleOCR with English recognition and disables document orientation classification, document unwarping, and text-line orientation classification.

**GPU compatibility note:** The exact PaddlePaddle GPU installation command depends on the supported CUDA/cuDNN combination. Do not blindly copy a command intended for a different CUDA version. Verify GPU availability using the installed PaddlePaddle version before running the OCR worker.

---

## 8. Model and Voice Assets

The project uses external model and voice files. These are not ordinary Python dependencies and should be stored locally on the machine that uses them.

### 8.1 YOLO model

The current laptop code refers to:

```text
~/smartcap/yolo11s.pt
```

Make sure the file exists at the configured path.

### 8.2 Piper voice

The current laptop code refers to:

```text
~/smartcap/voices/en_US-lessac-medium.onnx
```

The corresponding voice configuration file may also be required:

```text
~/smartcap/voices/en_US-lessac-medium.onnx.json
```

Make sure the voice model and its matching configuration file are present.

The voice filename must match the `PIPER_MODEL` value in `live_yolo.py`.

### 8.3 Check configured paths

Before starting the application, verify:

```bash
ls -lh ~/smartcap/yolo11s.pt
ls -lh ~/smartcap/voices/en_US-lessac-medium.onnx
ls -lh ~/smartcap/voices/en_US-lessac-medium.onnx.json
```

If your project is stored in another directory, either place the assets in the paths expected by the code or update the paths in the configuration section.

---

## 9. Running the Complete System

The final setup is started manually. It does not depend on a systemd boot service or automatic startup.

Start the components in the following order.

### 9.1 Step 1 – Start the Raspberry Pi application

On the Raspberry Pi, activate the Pi environment and start the verified Pi-side program.

Example command pattern:

```bash
cd /path/to/Smart-Cap
source pi-env/bin/activate
python3 smartcap_pi.py
```

Replace `/path/to/Smart-Cap` with the actual project directory on the Pi.

The filename above must match the verified final Pi-side script. If the final script has a different name, use that name instead.

Confirm that the camera and communication services start without errors.

### 9.2 Step 2 – Start the OCR worker on the Acer

On the Acer laptop, open a terminal:

```bash
cd /path/to/Smart-Cap
source ocr-env/bin/activate
python3 src/ocr_worker.py
```

The worker initialises PaddleOCR and listens locally at:

```text
127.0.0.1:6002
```

Keep this terminal open while using the application.

Expected startup messages include:

```text
[OCR] Initialising PaddleOCR...
[OCR] Ready; listening on 127.0.0.1:6002
```

### 9.3 Step 3 – Start the main laptop application

Open a second terminal on the Acer laptop:

```bash
cd /path/to/Smart-Cap
source ai-env/bin/activate
python3 src/live_yolo.py
```

Keep this terminal open. The program connects to the Raspberry Pi and communicates with the local OCR worker.

**Path note:** The current code uses model and voice paths under `~/smartcap/`. If the repository is cloned as `~/Smart-Cap`, the code may still expect assets under `~/smartcap/`. This is acceptable only if those configured paths exist. Update the paths or place the assets accordingly.

### 9.4 Step 4 – Verify operation

Check each function separately:

1. Confirm that the Pi camera feed reaches the laptop.
2. Confirm that the laptop detects objects in Object Detection Mode.
3. Confirm that selected object colours are announced where supported.
4. Switch to Text Reading Mode and show a printed page to the camera.
5. Confirm that PaddleOCR returns recognised text.
6. Confirm that Piper generates speech.
7. Confirm that the audio reaches the Pi and plays through the headphones.
8. Test switching between modes using the headphone play/pause control.

Do not troubleshoot all components at once. Identify the first stage that fails and test that component independently.

---

## 10. Configuration Values to Personalise

Before running the project on a new network or computer, review the configuration values in the source files.

| Setting | Where to check | What to enter |
|---|---|---|
| Raspberry Pi IP | `src/live_yolo.py` | Current Pi Wi-Fi IP address |
| Camera port | Laptop and Pi programs | Matching port; current laptop setting is `5000` |
| Audio port | Laptop and Pi programs | Matching port; current laptop setting is `6000` |
| Mode port | Laptop and Pi programs | Matching port; current laptop setting is `6001` |
| OCR worker host | `src/live_yolo.py` | Keep `127.0.0.1` when worker runs on the same laptop |
| OCR worker port | `src/live_yolo.py` and `src/ocr_worker.py` | Keep `6002` on both sides |
| YOLO model path | `src/live_yolo.py` | Actual location of `yolo11s.pt` |
| Piper executable | `src/live_yolo.py` | `piper` if available on the environment's PATH |
| Piper voice path | `src/live_yolo.py` | Actual `.onnx` voice model location |
| Camera device | Pi-side program | Device detected on the Pi, commonly `/dev/video0` |
| Bluetooth device | Raspberry Pi Bluetooth settings | Headphone MAC address shown by `bluetoothctl` |

Never copy example IP addresses or Bluetooth addresses from this document as if they were your own. Enter the values reported by your devices.

---

## 11. Troubleshooting and Important Tips

### 11.1 Laptop cannot connect to the Pi

- Confirm both devices are connected to the same Wi-Fi network.
- Re-run `hostname -I` on the Pi and update `PI_IP` in `live_yolo.py`.
- Confirm the Pi-side application is running.
- Confirm the client and server use matching ports.
- Check firewall rules on the machine hosting the server.

### 11.2 Camera feed is unavailable

- Check the USB camera connection.
- Run `ls /dev/video*` on the Pi.
- Verify that the Pi-side program uses the correct camera device.
- Close other applications that may already be using the camera.

### 11.3 OCR worker does not start

- Activate `ocr-env`, not `ai-env`.
- Confirm PaddleOCR and the matching PaddlePaddle package are installed in `ocr-env`.
- Check whether port `6002` is already in use.
- Read the complete terminal error before changing packages.

### 11.4 YOLO does not detect the GPU

- Run `nvidia-smi`.
- Activate `ai-env`.
- Check `torch.cuda.is_available()`.
- Install a PyTorch build compatible with the installed NVIDIA driver and supported CUDA runtime.
- Confirm the YOLO model path exists.

### 11.5 Piper cannot generate speech

- Confirm that the `piper` executable is available:

```bash
which piper
```

- Confirm that the configured `.onnx` voice model exists.
- Confirm that the matching `.onnx.json` configuration file exists.
- Check the configured voice path in `live_yolo.py`.

### 11.6 No audio from the headphones

- Confirm that the Soundcore Q20i is connected to the Raspberry Pi.
- Check that it is selected as the active audio output.
- Test normal audio playback on the Pi independently of Smart Cap.
- Confirm that the Pi audio receiver is running and that the laptop can reach its audio port.
- Keep the headphones sufficiently charged.

### 11.7 High latency or slow performance

- Keep the camera resolution and frame rate appropriate for the Wi-Fi connection.
- Avoid running unnecessary applications on the Pi.
- Ensure YOLO uses the laptop GPU when available.
- Avoid starting multiple copies of the OCR worker or main application.
- Keep the OCR worker running in its own terminal while the main application is active.

### 11.8 Avoid these common mistakes

- Do not use the laptop's IP address where the Pi's IP address is required.
- Do not change a port on only one side of a TCP connection.
- Do not set the OCR worker host to the Pi's IP; it runs locally on the laptop.
- Do not run `live_yolo.py` in the OCR environment.
- Do not run `ocr_worker.py` in the YOLO environment unless dependencies have deliberately been combined.
- Do not assume that a successful Python import means GPU acceleration is working.
- Do not upload virtual environments, model weights, private configuration files, or generated audio to GitHub.

---

## 12. Final Operating Checklist

Use this checklist before each demonstration.

### Raspberry Pi

- [ ] Pi is powered and booted.
- [ ] Pi is connected to Wi-Fi.
- [ ] Current Pi IP address is known.
- [ ] Logitech C270 is detected.
- [ ] Soundcore Q20i is paired and connected.
- [ ] Audio output works.
- [ ] Final Pi-side application is running.

### Acer Laptop

- [ ] Laptop is connected to the same Wi-Fi network.
- [ ] `PI_IP` contains the current Pi IP address.
- [ ] YOLO model file is present.
- [ ] Piper voice model and JSON configuration are present.
- [ ] GPU-enabled PyTorch is working.
- [ ] PaddleOCR environment is working.
- [ ] OCR worker is running on port `6002`.
- [ ] Main `live_yolo.py` program is running.

### Functional test

- [ ] Camera stream is received.
- [ ] Object Detection Mode works.
- [ ] Colour announcements work for supported objects.
- [ ] Text Reading Mode works.
- [ ] Speech is audible through the headphones.
- [ ] Headphone control switches modes correctly.

---

## 13. Limitations and Safety

Smart Cap is an educational assistive-technology prototype. Object detection and OCR performance depend on camera quality, lighting, viewing angle, network conditions, model performance, and the printed text.

The system may fail to recognise objects or text, may produce incorrect descriptions, and may experience delays. It must not be treated as a safety-critical navigation or obstacle-avoidance device.

It is not a replacement for prescribed vision aids, mobility tools, a trained guide, or professional assistance. Users should continue to rely on established mobility and safety practices.

---

## 14. Future Development

Potential future improvements include:

- Reducing end-to-end processing and speech latency.
- Improving detection and OCR performance in different lighting conditions.
- Making model and voice paths configurable instead of hard-coded.
- Improving reconnection handling when Wi-Fi or Bluetooth disconnects.
- Reducing dependence on the laptop for a more compact, independent wearable system.
- Adding further assistive features after evaluating their reliability.

---

## 15. Final Notes for Contributors

Before using this documentation to reproduce the project:

1. Use the final source files from the repository, not scripts stored in `archive/`.
2. Verify that the final Raspberry Pi-side program is included and matches the laptop-side ports and message protocol.
3. Replace all example IP addresses and paths with values from the actual setup.
4. Install GPU frameworks that match the target computer's driver and CUDA environment.
5. Test camera streaming, OCR, object detection, TTS, and headphone playback separately before testing the complete system.

The project is designed to be started manually, with the Raspberry Pi application, OCR worker, and main laptop application running in their respective terminals.
