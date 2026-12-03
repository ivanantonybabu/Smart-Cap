import socket
from evdev import InputDevice, list_devices, ecodes

# CHANGE THIS TO YOUR ACER LAPTOP'S IP
LAPTOP_IP = "10.220.139.66"

MODE_PORT = 6001

# Find Soundcore Q20i automatically
device = None

for path in list_devices():
    dev = InputDevice(path)

    if "soundcore Q20i" in dev.name:
        device = dev
        break

if device is None:
    print("Soundcore Q20i not found!")
    exit(1)

print("Connected to:", device.name)

mode = "OBJECT"

def send_mode(mode):
    try:
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(3)

        client.connect((LAPTOP_IP, MODE_PORT))
        client.sendall(mode.encode())

        response = client.recv(1024)
        client.close()

        if response == b"OK":
            print("Mode sent successfully:", mode)

    except Exception as e:
        print("Network error:", e)


print("\nInitial mode: OBJECT DETECTION")
print("Press Play/Pause to switch modes.")

try:
    for event in device.read_loop():

        if event.type == ecodes.EV_KEY and event.value == 1:

            if event.code in (
                ecodes.KEY_PLAYCD,
                ecodes.KEY_PAUSECD
            ):

                if mode == "OBJECT":
                    mode = "OCR"
                else:
                    mode = "OBJECT"

                if mode == "OBJECT":
                    print("\nMODE: OBJECT DETECTION")
                else:
                    print("\nMODE: OCR READING")

                send_mode(mode)

except KeyboardInterrupt:
    print("\nButton monitor stopped.")
