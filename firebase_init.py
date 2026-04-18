import os
import json
import firebase_admin
from firebase_admin import credentials, firestore, auth
from logger import get_logger

logger = get_logger("book_agent.firebase_init")

_firebase_initialized = False

def initialize_firebase():
    """Initialize Firebase app if not already initialized."""
    global _firebase_initialized
    
    if _firebase_initialized or firebase_admin._apps:
        return True
    
    try:
        # 1. OPTION A: Load from Environment Variable (Secure Secret)
        creds_json = os.environ.get("FIREBASE_CREDENTIALS_JSON")
        if creds_json:
            logger.info("Initializing Firebase from environment variable (Secret)")
            cred_dict = json.loads(creds_json)
            cred = credentials.Certificate(cred_dict)
            firebase_admin.initialize_app(cred)
            _firebase_initialized = True
            return True
            
        # 2. OPTION B: Fallback to physical file
        BASE_DIR = os.environ.get("BASE_DIR", "")
        creds_path = os.path.join(BASE_DIR, "google-services.json") if BASE_DIR else "google-services.json"
        
        if os.path.exists(creds_path):
            logger.info(f"Initializing Firebase from physical file: {creds_path}")
            cred = credentials.Certificate(creds_path)
            firebase_admin.initialize_app(cred)
            _firebase_initialized = True
            return True
        else:
            logger.error("Firebase credentials not found (No FIREBASE_CREDENTIALS_JSON env or google-services.json file)")
            return False
            
    except Exception as e:
        logger.error(f"Failed to initialize Firebase: {e}")
        return False

def get_firestore_client():
    """Get Firestore client, initializing Firebase if needed."""
    if not firebase_admin._apps:
        if not initialize_firebase():
            return None
    return firestore.client()

def get_auth():
    """Get Firebase Auth, initializing Firebase if needed."""
    if not firebase_admin._apps:
        if not initialize_firebase():
            return None
    return auth
