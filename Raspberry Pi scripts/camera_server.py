import cv2
import socket
import struct

PI_IP = "0.0.0.0"
PORT = 5000

# Open Logitech C270
camera = cv2.VideoCapture(0)

# Configure camera for high-resolution MJPEG capture
camera.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*'MJPG')
)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
camera.set(cv2.CAP_PROP_FPS, 30)

# Check camera
if not camera.isOpened():
    print("ERROR: Camera could not be opened")
    exit()

print(
    "Camera resolution:",
    int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
    "x",
    int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
)

print("Camera FPS:", camera.get(cv2.CAP_PROP_FPS))

# Create TCP server
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

server.bind((PI_IP, PORT))
server.listen(1)

print(f"Camera server running on port {PORT}")
print("Waiting for laptop connection...")

try:
    while True:
        conn, addr = server.accept()
        print("Laptop connected:", addr)

        try:
            while True:
                ret, frame = camera.read()

                if not ret:
                    print("Camera frame unavailable")
                    break

                # Compress frame into JPEG
                success, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 75]
                )

                if not success:
                    continue

                data = encoded.tobytes()

                # Send frame size followed by image data
                conn.sendall(struct.pack("!I", len(data)))
                conn.sendall(data)

        except (ConnectionError, BrokenPipeError):
            print("Laptop disconnected")

        finally:
            conn.close()

except KeyboardInterrupt:
    print("\nStopping camera server")

finally:
    camera.release()
    server.close()
