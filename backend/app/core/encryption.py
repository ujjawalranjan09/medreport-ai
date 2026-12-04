import os
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from app.core.config import settings

def _get_key() -> bytes:
    key_hex = settings.AES_STORAGE_KEY
    return bytes.fromhex(key_hex)[:32]

def encrypt_file_data(data: bytes) -> bytes:
    """
    Encrypts byte payload using AES-256-GCM.
    Prepends the 12-byte IV and 16-byte authentication tag to the ciphertext.
    """
    key = _get_key()
    iv = os.urandom(12)
    encryptor = Cipher(
        algorithms.AES(key),
        modes.GCM(iv),
        backend=default_backend()
    ).encryptor()
    
    ciphertext = encryptor.update(data) + encryptor.finalize()
    return iv + encryptor.tag + ciphertext

def decrypt_file_data(encrypted_data: bytes) -> bytes:
    """
    Decrypts byte payload using AES-256-GCM.
    Extracts 12-byte IV, 16-byte tag, and ciphertext.
    """
    if len(encrypted_data) < 28:
        raise ValueError("Invalid encrypted data length")
    
    key = _get_key()
    iv = encrypted_data[:12]
    tag = encrypted_data[12:28]
    ciphertext = encrypted_data[28:]
    
    decryptor = Cipher(
        algorithms.AES(key),
        modes.GCM(iv, tag),
        backend=default_backend()
    ).decryptor()
    
    return decryptor.update(ciphertext) + decryptor.finalize()
