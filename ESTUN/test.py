# PC side: TCP server the ESTUN robot connects to. Start this BEFORE the robot program.
# Type "dx dy dz" in mm (offset from taught PREF, max 50), or "q" to quit.
import socket
import threading
import time

PORT = 8888
LIMIT = 50.0

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("0.0.0.0", PORT))
srv.listen(1)
print(f"Waiting for robot on port {PORT}... (start the robot program now)")
conn, addr = srv.accept()
print("Robot connected from", addr[0], "| robot says:", conn.recv(1024).decode())

lock = threading.Lock()
running = True


def keep_alive():
    # Robot read times out after 20 s, so send a no-op every 5 s while idle.
    while running:
        time.sleep(5)
        with lock:
            if running:
                conn.sendall(b"[2,0,0,0]")


threading.Thread(target=keep_alive, daemon=True).start()

try:
    while True:
        text = input("\nOffset from PREF 'dx dy dz' in mm, or q: ").strip()
        if text.lower() == "q":
            break
        try:
            dx, dy, dz = (float(v) for v in text.split())
        except ValueError:
            print("Enter three numbers, e.g. 0 0 20")
            continue
        if max(abs(dx), abs(dy), abs(dz)) > LIMIT:
            print(f"Refused: max {LIMIT} mm")
            continue
        if input(f"Move to PREF + ({dx}, {dy}, {dz}) mm? Type yes: ").strip().lower() != "yes":
            continue
        with lock:  # no keep-alives while the robot is moving
            conn.sendall(f"[1,{dx},{dy},{dz}]".encode())
            print("Robot:", conn.recv(1024).decode())
except KeyboardInterrupt:
    print("\nStopped. Stop the robot from the pendant if it is still moving.")
finally:
    with lock:
        running = False
        try:
            conn.sendall(b"[0,0,0,0]")
        except OSError:
            pass
    conn.close()
    srv.close()
