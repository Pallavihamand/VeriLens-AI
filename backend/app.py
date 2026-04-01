import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from preprocessing.face_detection import detect_face
import uvicorn

# 🔐 AUTH & DATABASE IMPORTS
from sqlalchemy import create_engine, Column, Integer, String, Float, ForeignKey, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base, Session
from sqlalchemy.sql import func
from passlib.context import CryptContext
from jose import jwt
from datetime import datetime, timedelta

# ===============================
# 🚀 FASTAPI APP
# ===============================
app = FastAPI(title="Deepfake Image Authentication API")

# ===============================
# 🤖 LOAD MODEL
# ===============================
MODEL_PATH = "model/deepfake_model.keras"
model = load_model(MODEL_PATH)
IMG_SIZE = 224

# ===============================
# 🗄 DATABASE CONFIG (MySQL)
# ===============================
DATABASE_URL = "mysql+pymysql://root:Pallavi%4095@127.0.0.1:3306/deepfake_db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# ===============================
# 👤 DATABASE MODELS
# ===============================
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100))
    email = Column(String(100), unique=True)
    password = Column(String(200))


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    result = Column(String(20))
    confidence = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


Base.metadata.create_all(bind=engine)

# ===============================
# 🔐 AUTH CONFIG
# ===============================
SECRET_KEY = "supersecretkey"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer()

# ===============================
# 🔧 DATABASE DEPENDENCY
# ===============================
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ===============================
# 🔐 PASSWORD FUNCTIONS
# ===============================
def hash_password(password: str):
    return pwd_context.hash(password)

def verify_password(plain, hashed):
    return pwd_context.verify(plain, hashed)

# ===============================
# 🔑 JWT FUNCTIONS
# ===============================
def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    try:
        token = credentials.credentials
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")

        if user_id is None:
            raise HTTPException(status_code=401, detail="Invalid token")

        user = db.query(User).filter(User.id == int(user_id)).first()

        if user is None:
            raise HTTPException(status_code=401, detail="User not found")

        return user

    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

# ===============================
# 🏠 HOME
# ===============================
@app.get("/")
def home():
    return {"message": "Deepfake Image Authentication API is Running"}

# ===============================
# 📝 REGISTER
# ===============================
@app.post("/register")
def register(name: str, email: str, password: str, db: Session = Depends(get_db)):

    existing_user = db.query(User).filter(User.email == email).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="Email already registered")

    hashed_password = hash_password(password)

    user = User(name=name, email=email, password=hashed_password)
    db.add(user)
    db.commit()

    return {"message": "User registered successfully"}

# ===============================
# 🔑 LOGIN
# ===============================
@app.post("/login")
def login(email: str, password: str, db: Session = Depends(get_db)):

    user = db.query(User).filter(User.email == email).first()

    if not user or not verify_password(password, user.password):
        raise HTTPException(status_code=400, detail="Invalid Credentials")

    access_token = create_access_token(data={"sub": str(user.id)})

    return {"access_token": access_token, "token_type": "bearer"}

# ===============================
# 🔍 PREDICT (SECURED)
# ===============================
@app.post("/predict/")
async def predict_image(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    try:
        # ---------------- READ IMAGE ----------------
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid Image")

        # ---------------- FACE DETECTION ----------------
        face = detect_face(img)

        if face is None:
            raise HTTPException(status_code=400, detail="No face detected")

        # ---------------- PREPROCESS ----------------
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        face = preprocess_input(face)
        face = np.expand_dims(face, axis=0)

        # ---------------- MODEL PREDICTION ----------------
        prediction = model.predict(face)[0][0]
        result = "Fake" if prediction > 0.5 else "Real"

        # 🔥 DEBUG PRINT (remove later)
        print("Logged User ID:", current_user.id)

        # ---------------- SAVE TO DATABASE ----------------
        prediction_record = Prediction(
            user_id=current_user.id,
            result=result,
            confidence=float(prediction)
        )

        db.add(prediction_record)
        db.commit()
        db.refresh(prediction_record)   # 🔥 IMPORTANT

        return {
            "result": result,
            "confidence": float(prediction)
        }

    except HTTPException:
        raise

    except Exception as e:
        print("Prediction Error:", str(e))  # 🔥 Show real error in terminal
        raise HTTPException(status_code=500, detail="Prediction failed")
# ===============================
# 📜 HISTORY (SECURED)
# ===============================
@app.get("/history")
def get_history(
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db)
):

    records = db.query(Prediction).filter(
        Prediction.user_id == current_user.id
    ).all()

    return [
        {
            "id": record.id,
            "result": record.result,
            "confidence": record.confidence,
            "created_at": record.created_at
        }
        for record in records
    ]

# ===============================
# 🚀 RUN
# ===============================
if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)