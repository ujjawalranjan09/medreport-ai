import json
from datetime import datetime, timezone
from sqlalchemy.orm import Session
from sqlalchemy import desc
from app.models.entities import AuditLog
from app.core.security import compute_hash_chain

GENESIS_HASH = "0000000000000000000000000000000000000000000000000000000000000000"

class AuditLogService:
    @staticmethod
    def log_event(
        db: Session,
        action_type: str,
        resource_ref: str,
        actor_id: str = None,
        details: dict = None
    ) -> AuditLog:
        """
        Appends an immutable audit log cryptographically linked to the previous entry
        via SHA-256 hash chaining (record_hash = SHA256(prev_hash || payload)).
        """
        if details is None:
            details = {}
            
        last_log = db.query(AuditLog).order_by(desc(AuditLog.timestamp), desc(AuditLog.log_id)).first()
        prev_hash = last_log.record_hash if last_log else GENESIS_HASH
        
        now = datetime.now(timezone.utc)
        ts_str = now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        payload = {
            "actor_id": str(actor_id) if actor_id else "SYSTEM",
            "action_type": action_type,
            "resource_ref": resource_ref,
            "details": details,
            "timestamp": ts_str
        }
        
        record_hash = compute_hash_chain(prev_hash, payload)
        
        audit_entry = AuditLog(
            actor_id=actor_id,
            action_type=action_type,
            resource_ref=resource_ref,
            details={"raw_payload": payload, "meta": details},
            timestamp=now,
            prev_hash=prev_hash,
            record_hash=record_hash
        )
        db.add(audit_entry)
        db.commit()
        db.refresh(audit_entry)
        return audit_entry

    @staticmethod
    def verify_integrity(db: Session) -> dict:
        """
        Validates hash chain continuity across the entire audit log.
        """
        logs = db.query(AuditLog).order_by(AuditLog.timestamp.asc(), AuditLog.log_id.asc()).all()
        
        expected_prev = GENESIS_HASH
        tampered_entries = []
        
        for idx, entry in enumerate(logs):
            if entry.prev_hash != expected_prev:
                tampered_entries.append({
                    "log_id": entry.log_id,
                    "reason": "Previous hash link broken",
                    "expected_prev": expected_prev,
                    "actual_prev": entry.prev_hash,
                    "index": idx
                })
            
            payload = entry.details.get("raw_payload") if (entry.details and "raw_payload" in entry.details) else {
                "actor_id": str(entry.actor_id) if entry.actor_id else "SYSTEM",
                "action_type": entry.action_type,
                "resource_ref": entry.resource_ref,
                "details": entry.details,
                "timestamp": entry.timestamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ") if entry.timestamp else ""
            }
            computed_hash = compute_hash_chain(entry.prev_hash, payload)
            if computed_hash != entry.record_hash:
                tampered_entries.append({
                    "log_id": entry.log_id,
                    "reason": "Hash mismatch",
                    "expected_hash": computed_hash,
                    "stored_hash": entry.record_hash,
                    "index": idx
                })
            
            expected_prev = entry.record_hash
            
        return {
            "total_records": len(logs),
            "is_valid": len(tampered_entries) == 0,
            "tampered_entries": tampered_entries,
            "latest_hash": expected_prev
        }
