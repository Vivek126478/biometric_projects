import serial
from PIL import Image
import os
import time

PORT = "COM12"          # change if needed
BAUD = 115200          # MUST match Arduino UNO code
WIDTH = 256
HEIGHT = 288
PACKED_SIZE = 36864    # 256*288 / 2

SAVE_DIR = "fingerprints"

USER_ID = input("Enter User ID: ").strip()
if not USER_ID:
    print("User ID cannot be empty!")
    exit(1)

os.makedirs(SAVE_DIR, exist_ok=True)

ser = serial.Serial(PORT, BAUD, timeout=2)
time.sleep(2)  # allow Arduino reset

img_count = 1

try:
    while True:
        print(f"\nWaiting for fingerprint image of user: {USER_ID}")

        # --- Wait for IMG_START safely ---
        start_time = time.time()
        while True:
            if time.time() - start_time > 15:
                print("Timeout waiting for IMG_START")
                break

            line = ser.readline().decode(errors="ignore").strip()
            if line == "IMG_START":
                break

        print(f"Receiving fingerprint {img_count} for user '{USER_ID}'...")

        raw = bytearray()

        # --- Read until IMG_END ---
        while True:
            chunk = ser.read(32)
            if not chunk:
                continue

            raw.extend(chunk)

            if b"IMG_END" in raw:
                raw = raw.split(b"IMG_END")[0]
                break

        print("Total raw bytes received:", len(raw))

        if len(raw) < 10000:
            print("ERROR: Too little data, skipping this image")
            continue

        # --- Extract R307 image payload ---
        payload = bytearray()
        i = 0

        while i + 9 < len(raw):
            if raw[i] == 0xEF and raw[i+1] == 0x01:
                pkt_type = raw[i+6]
                length = (raw[i+7] << 8) | raw[i+8]
                data_len = length - 2

                start = i + 9
                end = start + data_len

                if end > len(raw):
                    break

                if pkt_type == 0x02:  # DATA packet
                    payload.extend(raw[start:end])

                elif pkt_type == 0x08:  # END packet
                    break

                i = end + 2  # skip checksum
            else:
                i += 1

        print("Payload bytes:", len(payload))

        # --- Pad if UNO dropped bytes ---
        if len(payload) < PACKED_SIZE:
            missing = PACKED_SIZE - len(payload)
            print(f"Padding missing {missing} bytes")
            payload.extend([0x00] * missing)
        else:
            payload = payload[:PACKED_SIZE]

        # --- Convert 4-bit packed → 8-bit grayscale ---
        pixels = bytearray()

        for b in payload:
            pixels.append(((b >> 4) & 0x0F) * 17)
            pixels.append((b & 0x0F) * 17)

        pixels = pixels[:WIDTH * HEIGHT]

        img = Image.frombuffer("L", (WIDTH, HEIGHT), bytes(pixels))
        img = img.transpose(Image.FLIP_TOP_BOTTOM)

        filename = f"{USER_ID}_{img_count}.png"
        path = os.path.join(SAVE_DIR, filename)
        img.save(path)

        print(f"Saved: {path}")

        img_count += 1
        print("Press Ctrl+C to stop\n")
        time.sleep(3)

except KeyboardInterrupt:
    print("\nCapture stopped by user.")

finally:
    ser.close()