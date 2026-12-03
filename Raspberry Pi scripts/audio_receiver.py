import socket
import struct
import subprocess

HOST = "0.0.0.0"
PORT = 6000
AUDIO_FILE = "/tmp/smartcap_received.wav"

def receive_exact(conn, size):
    data = bytearray()

    while len(data) < size:
        packet = conn.recv(min(4096, size - len(data)))

        if not packet:
            return None

        data.extend(packet)

    return bytes(data)


server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(5)

print("Smart Cap Audio Receiver Started")
print("Listening on port 6000...")

try:
    while True:
        conn, address = server.accept()
        print("Laptop connected:", address)

        try:
            size_data = receive_exact(conn, 4)

            if size_data is None:
                continue

            file_size = struct.unpack("!I", size_data)[0]

            if file_size == 0 or file_size > 50 * 1024 * 1024:
                print("Invalid audio file size")
                conn.sendall(b"ER")
                continue

            audio_data = receive_exact(conn, file_size)

            if audio_data is None:
                print("Incomplete audio transfer")
                conn.sendall(b"ER")
                continue

            with open(AUDIO_FILE, "wb") as f:
                f.write(audio_data)

            print("Audio received. Playing...")

            subprocess.run(
                ["paplay", AUDIO_FILE],
                check=True
            )

            print("Playback completed!")
            conn.sendall(b"OK")

        except Exception as e:
            print("Error:", e)
            try:
                conn.sendall(b"ER")
            except OSError:
                pass

        finally:
            conn.close()

except KeyboardInterrupt:
    print("\nReceiver stopped.")

finally:
    server.close()
