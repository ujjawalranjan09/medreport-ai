from datetime import datetime, timezone
from typing import Optional

from sqlalchemy.orm import Session

from app.core.key_management import VaultKeyProvider, get_key_provider
from app.models.entities import PHITokenVault


def rotate_phi_vault_keys(
    db: Session,
    provider: Optional[VaultKeyProvider] = None,
    batch_size: int = 100,
) -> int:
    """Re-wrap vault DEKs to the active KEK/KMS key without touching ciphertext."""
    provider = provider or get_key_provider()
    rotated_count = 0

    while True:
        rows = (
            db.query(PHITokenVault)
            .filter(
                PHITokenVault.key_provider == provider.name,
                PHITokenVault.kek_id != provider.active_key_id,
            )
            .limit(batch_size)
            .all()
        )
        if not rows:
            break
        for row in rows:
            material = provider.rewrap_data_key(bytes(row.wrapped_dek), row.kek_id)
            row.wrapped_dek = material.wrapped
            row.kek_id = material.key_id
            row.rotated_at = datetime.now(timezone.utc)
        db.commit()
        rotated_count += len(rows)

    return rotated_count
