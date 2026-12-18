from app.core.database import SessionLocal
from app.services.phi_key_rotation import rotate_phi_vault_keys


def main() -> None:
    db = SessionLocal()
    try:
        count = rotate_phi_vault_keys(db)
        print(f"Re-wrapped {count} PHI vault data key(s) to the active key.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
