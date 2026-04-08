import argparse
import base64
import hashlib
import hmac
import json
import secrets
from pathlib import Path

import cv2 # type: ignore
import numpy as np # type: ignore
from skimage.morphology import thin # type: ignore


BASE_DIR = Path(__file__).resolve().parent
FINGERPRINTS_DIR = BASE_DIR / "fingerprints"
OUTPUT_DIR = BASE_DIR / "lab4_outputs"
DEFAULT_DOCUMENT = BASE_DIR / "lab4_confidential_document.txt"
GRID_ROWS = 16
GRID_COLS = 16
FEATURE_VECTOR_LENGTH = GRID_ROWS * GRID_COLS * 2
SECRET_KEY_LENGTH_BYTES = 16
REPETITION_FACTOR = FEATURE_VECTOR_LENGTH // (SECRET_KEY_LENGTH_BYTES * 8)
PBKDF2_ITERATIONS = 120_000


def load_fingerprint_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Fingerprint image not found: {image_path}")

    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    return binary


def thin_fingerprint(binary_image):
    normalized = binary_image // 255
    thinned = thin(normalized)
    return (thinned * 255).astype(np.uint8)


def extract_minutiae(thinned_image):
    minutiae = []
    height, width = thinned_image.shape

    for row in range(1, height - 1):
        for column in range(1, width - 1):
            if thinned_image[row, column] != 255:
                continue

            neighbors = [
                thinned_image[row - 1, column],
                thinned_image[row - 1, column + 1],
                thinned_image[row, column + 1],
                thinned_image[row + 1, column + 1],
                thinned_image[row + 1, column],
                thinned_image[row + 1, column - 1],
                thinned_image[row, column - 1],
                thinned_image[row - 1, column - 1],
                thinned_image[row - 1, column],
            ]
            neighbors = [1 if value == 255 else 0 for value in neighbors]
            crossing_number = sum(
                abs(neighbors[index] - neighbors[index + 1])
                for index in range(8)
            ) // 2

            if crossing_number == 1:
                minutiae.append((row, column, 0))
            elif crossing_number == 3:
                minutiae.append((row, column, 1))

    return minutiae


def build_biometric_vector(minutiae, image_shape, grid_rows=GRID_ROWS, grid_cols=GRID_COLS):
    height, width = image_shape
    vector = np.zeros(grid_rows * grid_cols * 2, dtype=np.uint8)

    for row, column, minutia_type in minutiae:
        grid_row = min(int(row * grid_rows / height), grid_rows - 1)
        grid_col = min(int(column * grid_cols / width), grid_cols - 1)
        cell_index = grid_row * grid_cols + grid_col
        feature_index = (cell_index * 2) + minutia_type
        vector[feature_index] = 1

    return vector


def fingerprint_to_feature_vector(image_path):
    binary_image = load_fingerprint_image(image_path)
    thinned_image = thin_fingerprint(binary_image)
    minutiae = extract_minutiae(thinned_image)
    feature_vector = build_biometric_vector(minutiae, thinned_image.shape)
    return {
        "feature_vector": feature_vector,
        "minutiae_count": len(minutiae),
        "image_shape": list(thinned_image.shape),
    }


def bytes_to_bits(byte_data):
    return np.array(
        [(byte >> bit) & 1 for byte in byte_data for bit in range(7, -1, -1)],
        dtype=np.uint8,
    )


def bits_to_bytes(bit_array):
    if len(bit_array) % 8 != 0:
        raise ValueError("Bit array length must be divisible by 8")

    output = bytearray()
    for index in range(0, len(bit_array), 8):
        value = 0
        for bit in bit_array[index:index + 8]:
            value = (value << 1) | int(bit)
        output.append(value)
    return bytes(output)


def repetition_encode(secret_bits, factor=REPETITION_FACTOR):
    return np.repeat(secret_bits, factor)


def repetition_decode(noisy_codeword, factor=REPETITION_FACTOR):
    decoded_bits = []
    for index in range(0, len(noisy_codeword), factor):
        block = noisy_codeword[index:index + factor]
        decoded_bits.append(1 if int(block.sum()) >= ((factor / 2) + 0.5) else 0)
    return np.array(decoded_bits, dtype=np.uint8)


def xor_bits(left_bits, right_bits):
    return np.bitwise_xor(left_bits, right_bits)


def derive_master_key(secret_key, salt):
    return hashlib.pbkdf2_hmac("sha256", secret_key, salt, PBKDF2_ITERATIONS, dklen=32)


def keystream_bytes(key_material, nonce, length):
    stream = bytearray()
    counter = 0
    while len(stream) < length:
        block = hashlib.sha256(key_material + nonce + counter.to_bytes(4, "big")).digest()
        stream.extend(block)
        counter += 1
    return bytes(stream[:length])


def xor_bytes(left_bytes, right_bytes):
    return bytes(left ^ right for left, right in zip(left_bytes, right_bytes))


def encrypt_bytes(plaintext, secret_key):
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    master_key = derive_master_key(secret_key, salt)
    encryption_key = hashlib.sha256(master_key + b"enc").digest()
    mac_key = hashlib.sha256(master_key + b"mac").digest()
    keystream = keystream_bytes(encryption_key, nonce, len(plaintext))
    ciphertext = xor_bytes(plaintext, keystream)
    tag = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
    return salt, nonce, ciphertext, tag


def decrypt_bytes(ciphertext, secret_key, salt, nonce, tag):
    master_key = derive_master_key(secret_key, salt)
    encryption_key = hashlib.sha256(master_key + b"enc").digest()
    mac_key = hashlib.sha256(master_key + b"mac").digest()
    expected_tag = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(expected_tag, tag):
        raise ValueError("Authentication failed. Recovered key is invalid.")

    keystream = keystream_bytes(encryption_key, nonce, len(ciphertext))
    return xor_bytes(ciphertext, keystream)


def write_helper_package(helper_path, helper_payload):
    helper_path.write_text(json.dumps(helper_payload, indent=2), encoding="utf-8")


def read_helper_package(helper_path):
    return json.loads(helper_path.read_text(encoding="utf-8"))


def get_secret_key_from_input():
    while True:
        user_input = input("Enter secret key (minimum 16 characters): ").strip()
        if len(user_input) < 16:
            print("Secret key must be at least 16 characters long. Please try again.")
            continue
        secret_key = user_input.encode("utf-8")[:SECRET_KEY_LENGTH_BYTES]
        return secret_key


def enroll_and_encrypt(fingerprint_path, input_file, secret_key=None, output_dir=OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)

    if secret_key is None:
        secret_key = secrets.token_bytes(SECRET_KEY_LENGTH_BYTES)

    fingerprint_data = fingerprint_to_feature_vector(fingerprint_path)
    biometric_vector = fingerprint_data["feature_vector"]
    secret_bits = bytes_to_bits(secret_key)
    codeword_bits = repetition_encode(secret_bits)
    helper_bits = xor_bits(codeword_bits, biometric_vector)
    key_digest = hashlib.sha256(secret_key).hexdigest()

    plaintext = Path(input_file).read_bytes()
    salt, nonce, ciphertext, tag = encrypt_bytes(plaintext, secret_key)

    encrypted_file_path = output_dir / "encrypted_payload.bin"
    helper_file_path = output_dir / "helper_data.json"
    encrypted_file_path.write_bytes(ciphertext)

    helper_payload = {
        "scheme": "fuzzy_commitment_repetition_code",
        "fingerprint_label": Path(fingerprint_path).stem,
        "feature_vector_length": int(len(biometric_vector)),
        "secret_length_bits": int(len(secret_bits)),
        "repetition_factor": REPETITION_FACTOR,
        "helper_bits_b64": base64.b64encode(np.packbits(helper_bits).tobytes()).decode("utf-8"),
        "key_digest": key_digest,
        "salt_b64": base64.b64encode(salt).decode("utf-8"),
        "nonce_b64": base64.b64encode(nonce).decode("utf-8"),
        "tag_b64": base64.b64encode(tag).decode("utf-8"),
        "encrypted_file": encrypted_file_path.name,
        "original_filename": Path(input_file).name,
        "minutiae_count": fingerprint_data["minutiae_count"],
        "vector_density": round(float(biometric_vector.mean()), 4),
    }
    write_helper_package(helper_file_path, helper_payload)

    secret_key = None
    secret_bits = None
    codeword_bits = None
    biometric_vector = None
    fingerprint_data = None

    return helper_file_path, encrypted_file_path


def recover_key_from_fingerprint(fingerprint_path, helper_payload):
    fingerprint_data = fingerprint_to_feature_vector(fingerprint_path)
    presented_vector = fingerprint_data["feature_vector"]
    helper_bits = np.unpackbits(
        np.frombuffer(base64.b64decode(helper_payload["helper_bits_b64"]), dtype=np.uint8)
    )[: helper_payload["feature_vector_length"]]

    noisy_codeword = xor_bits(helper_bits, presented_vector)
    recovered_secret_bits = repetition_decode(noisy_codeword, helper_payload["repetition_factor"])
    recovered_key = bits_to_bytes(recovered_secret_bits)
    reencoded_codeword = repetition_encode(recovered_secret_bits, helper_payload["repetition_factor"])
    bit_errors = int(np.count_nonzero(reencoded_codeword != noisy_codeword))

    if hashlib.sha256(recovered_key).hexdigest() != helper_payload["key_digest"]:
        raise ValueError(
            "Fingerprint verification failed. The presented fingerprint could not regenerate the protected key."
        )

    return recovered_key, {
        "presented_minutiae_count": fingerprint_data["minutiae_count"],
        "bit_errors_after_decode": bit_errors,
    }


def verify_secret_key_with_helper(secret_key, helper_payload):
    expected_digest = helper_payload["key_digest"]
    provided_digest = hashlib.sha256(secret_key).hexdigest()
    return provided_digest == expected_digest


def decrypt_with_fingerprint(fingerprint_path, helper_file, secret_key=None, output_file=None):
    helper_payload = read_helper_package(helper_file)
    
    if secret_key is not None:
        if not verify_secret_key_with_helper(secret_key, helper_payload):
            raise ValueError("Secret key does not match the one used during encryption.")
        try:
            recovered_key_from_fp, _ = recover_key_from_fingerprint(fingerprint_path, helper_payload)
        except ValueError:
            raise ValueError("Fingerprint does not match the one used during encryption.")
        
        recovered_key = secret_key
    else:
        recovered_key, _ = recover_key_from_fingerprint(fingerprint_path, helper_payload)
    
    encrypted_file_path = Path(helper_file).parent / helper_payload["encrypted_file"]
    ciphertext = encrypted_file_path.read_bytes()

    plaintext = decrypt_bytes(
        ciphertext,
        recovered_key,
        base64.b64decode(helper_payload["salt_b64"]),
        base64.b64decode(helper_payload["nonce_b64"]),
        base64.b64decode(helper_payload["tag_b64"]),
    )

    if output_file is None:
        output_file = Path(helper_file).parent / f"decrypted_{helper_payload['original_filename']}"
    else:
        output_file = Path(output_file)

    output_file.write_bytes(plaintext)
    
    fingerprint_data = fingerprint_to_feature_vector(fingerprint_path)
    diagnostics = {
        "presented_minutiae_count": fingerprint_data["minutiae_count"],
        "secret_key_verified": True if secret_key is not None else False,
    }
    return output_file, diagnostics


def list_fingerprints(fingerprints_dir=FINGERPRINTS_DIR):
    fingerprints_dir = Path(fingerprints_dir)
    fingerprints = sorted(fingerprints_dir.glob("*.png"))
    return fingerprints


def select_fingerprint(fingerprints_dir=FINGERPRINTS_DIR):
    fingerprints = list_fingerprints(fingerprints_dir)
    if not fingerprints:
        raise ValueError(f"No fingerprint images found in {fingerprints_dir}")

    print("\nAvailable fingerprints:")
    for index, fingerprint in enumerate(fingerprints, 1):
        print(f"  {index}. {fingerprint.name}")

    while True:
        choice = input("Select fingerprint (enter number): ").strip()
        try:
            index = int(choice) - 1
            if 0 <= index < len(fingerprints):
                return fingerprints[index]
        except ValueError:
            pass
        print("Invalid selection. Please try again.")


def select_input_file():
    while True:
        file_path = input("Enter path to the file to encrypt: ").strip()
        file_path = Path(file_path)
        if file_path.exists() and file_path.is_file():
            return file_path
        print("File not found. Please try again.")


def select_helper_file():
    while True:
        file_path = input("Enter path to helper_data.json file: ").strip()
        file_path = Path(file_path)
        if file_path.exists() and file_path.is_file():
            return file_path
        print("File not found. Please try again.")


def interactive_encrypt():
    print("\n=== ENCRYPTION MODE ===")
    print("\nStep 1: Enter the secret key")
    secret_key = get_secret_key_from_input()
    
    print("\nStep 2: Select fingerprint to bind with the secret key")
    fingerprint_path = select_fingerprint()
    
    print("\nStep 3: Select the file to encrypt")
    input_file = select_input_file()

    print(f"\nEncrypting {input_file.name}...")
    print(f"  Using fingerprint: {fingerprint_path.name}")
    print(f"  Using provided secret key")

    helper_file, encrypted_file = enroll_and_encrypt(fingerprint_path, input_file, secret_key=secret_key)
    print("\n✓ Encryption complete")
    print(f"  Helper data: {helper_file}")
    print(f"  Encrypted payload: {encrypted_file}")
    print("  (Biometric template and original key were not persisted)")


def interactive_decrypt():
    print("\n=== DECRYPTION MODE ===")
    print("\nStep 1: Enter the secret key")
    secret_key = get_secret_key_from_input()
    
    print("\nStep 2: Select the fingerprint used during encryption")
    fingerprint_path = select_fingerprint()
    
    print("\nStep 3: Select the helper_data.json file")
    helper_file = select_helper_file()

    print(f"\nDecrypting using:")
    print(f"  Fingerprint: {fingerprint_path.name}")
    print(f"  Helper data: {helper_file.name}")
    print(f"  Provided secret key")

    try:
        output_file, diagnostics = decrypt_with_fingerprint(fingerprint_path, helper_file, secret_key=secret_key)
        print("\n✓ Decryption successful")
        print(f"  Output file: {output_file}")
        print(f"  Minutiae detected: {diagnostics['presented_minutiae_count']}")
        print(f"  Secret key verified: {diagnostics['secret_key_verified']}")
        
        print("\nDecrypted content:")
        print("-" * 60)
        with open(output_file) as f:
            print(f.read())
        print("-" * 60)
    except ValueError as error:
        print(f"\n✗ Decryption failed: {error}")


def show_menu():
    print("\n" + "=" * 50)
    print("   Lab 4: Fuzzy Commitment Scheme")
    print("=" * 50)
    print("1. Encrypt a file")
    print("2. Decrypt a file")
    print("3. Exit")
    print("=" * 50)


def main():
    while True:
        show_menu()
        choice = input("Select an option (1-3): ").strip()

        if choice == "1":
            try:
                interactive_encrypt()
            except Exception as error:
                print(f"Error: {error}")
        elif choice == "2":
            try:
                interactive_decrypt()
            except Exception as error:
                print(f"Error: {error}")
        elif choice == "3":
            print("Exiting. Goodbye!")
            break
        else:
            print("Invalid choice. Please select 1, 2, or 3.")


if __name__ == "__main__":
    main()
