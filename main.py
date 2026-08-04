
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import hmac
import json
import os
import secrets

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from database import Base, engine, get_db
from models import Dealer, PredictionHistory, PurchaseRequest, User, VehicleListing
from schemas import (
    CustomerRegisterSchema,
    DealerRegisterSchema,
    ListingCreateSchema,
    ListingUpdateSchema,
    LoginSchema,
    ManagerCreateSchema,
    PurchaseRequestCreateSchema,
    PurchaseRequestUpdateSchema,
    VehiclePredictionSchema,
)

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"

SECRET_KEY = os.getenv("SECRET_KEY", "replace-this-key")
ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "480"))
MANAGER_SETUP_CODE = os.getenv("MANAGER_SETUP_CODE", "")

# Create tables in the selected PostgreSQL database.
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="AutoValue AI Marketplace",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# Load trained model and categorical dropdown options
# ---------------------------------------------------------

MODEL_PATH = MODEL_DIR / "vehicle_price_model.pkl"
OPTIONS_PATH = MODEL_DIR / "encoding_options.json"

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model file not found: {MODEL_PATH}")

if not OPTIONS_PATH.exists():
    raise RuntimeError(f"Encoding options file not found: {OPTIONS_PATH}")

model = joblib.load(MODEL_PATH)

with open(OPTIONS_PATH, "r", encoding="utf-8") as file:
    encoding_options: dict[str, list[str]] = json.load(file)

FEATURE_COLUMNS = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
]


# ---------------------------------------------------------
# Password and authentication helpers
# ---------------------------------------------------------

def hash_password(password: str) -> str:
    """Create a secure PBKDF2 password hash."""
    salt = secrets.token_hex(16)

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        120_000,
    )

    return f"{salt}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Check whether a plain password matches a saved hash."""
    try:
        salt, expected_hash = stored_hash.split("$", 1)
    except (AttributeError, ValueError):
        return False

    calculated_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        120_000,
    ).hex()

    return hmac.compare_digest(calculated_hash, expected_hash)


def create_access_token(user: User) -> str:
    """Create a signed login token."""
    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=ACCESS_TOKEN_MINUTES
    )

    payload = {
        "sub": str(user.id),
        "role": user.role,
        "exp": expires_at,
    }

    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> User:
    """Return the active user represented by a Bearer token."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Please sign in to continue",
        )

    token = authorization.removeprefix("Bearer ").strip()

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = int(payload.get("sub"))
    except (JWTError, TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session is invalid or expired",
        )

    user = db.query(User).filter(User.id == user_id).first()

    if not user:
        raise HTTPException(status_code=401, detail="User not found")

    if user.status != "Active":
        raise HTTPException(status_code=403, detail="Account is not active")

    return user


def require_manager(
    current_user: User = Depends(get_current_user),
) -> User:
    """Allow only Manager accounts."""
    if current_user.role != "Manager":
        raise HTTPException(status_code=403, detail="Manager access required")

    return current_user


def require_dealer(
    current_user: User = Depends(get_current_user),
) -> User:
    """Allow only approved Dealer accounts."""
    if current_user.role != "Dealer":
        raise HTTPException(status_code=403, detail="Dealer access required")

    return current_user


def require_customer(
    current_user: User = Depends(get_current_user),
) -> User:
    """Allow only Customer accounts to submit purchase requests."""
    if current_user.role != "Customer":
        raise HTTPException(status_code=403, detail="Customer access required")

    return current_user


# ---------------------------------------------------------
# Machine-learning helpers
# ---------------------------------------------------------

def encode_value(column: str, value: str) -> int:
    """Encode a dropdown value exactly as it was encoded during training."""
    classes = encoding_options.get(column)

    if not classes:
        raise HTTPException(
            status_code=500,
            detail=f"Encoding configuration missing for {column}",
        )

    if value not in classes:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported {column}: {value}",
        )

    return classes.index(value)


def predict_vehicle_price(data: VehiclePredictionSchema) -> float:
    """Convert input values and return the model's recommended price."""
    encoded = {
        "name": encode_value("name", data.name),
        "year": data.year,
        "km_driven": data.km_driven,
        "fuel": encode_value("fuel", data.fuel),
        "seller_type": encode_value("seller_type", data.seller_type),
        "transmission": encode_value("transmission", data.transmission),
        "owner": encode_value("owner", data.owner),
        "mileage": data.mileage,
        "engine": data.engine,
        "max_power": data.max_power,
        "torque": data.torque,
        "seats": data.seats,
    }

    # Named columns prevent the sklearn feature-name warning.
    input_frame = pd.DataFrame([encoded], columns=FEATURE_COLUMNS)

    return max(float(model.predict(input_frame)[0]), 0.0)


def listing_to_dict(listing: VehicleListing, db: Session) -> dict:
    """Convert a listing row into a frontend-friendly response."""
    dealer = db.query(User).filter(User.id == listing.dealer_id).first()
    dealer_profile = (
        db.query(Dealer)
        .filter(Dealer.user_id == listing.dealer_id)
        .first()
    )

    return {
        "id": listing.id,
        "dealer_id": listing.dealer_id,
        "dealer_name": dealer_profile.business_name if dealer_profile else (
            dealer.full_name if dealer else "Verified Dealer"
        ),
        "dealer_city": dealer_profile.city if dealer_profile else listing.city,
        "name": listing.name,
        "year": listing.year,
        "km_driven": listing.km_driven,
        "fuel": listing.fuel,
        "seller_type": listing.seller_type,
        "transmission": listing.transmission,
        "owner": listing.owner,
        "mileage": listing.mileage,
        "engine": listing.engine,
        "max_power": listing.max_power,
        "torque": listing.torque,
        "seats": listing.seats,
        "predicted_price": listing.predicted_price,
        "listing_price": listing.listing_price,
        "color": listing.color,
        "city": listing.city,
        "registration_number": listing.registration_number,
        "condition": listing.condition,
        "description": listing.description,
        "image_url": listing.image_url,
        "status": listing.status,
        "created_at": listing.created_at,
    }


# ---------------------------------------------------------
# Public and account APIs
# ---------------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "AutoValue AI Marketplace API is running",
        "version": "3.0.0",
    }


@app.get("/options")
def prediction_options():
    """Supply dropdown values to the frontend."""
    return encoding_options


@app.post("/create-manager", status_code=201)
def create_manager(
    data: ManagerCreateSchema,
    db: Session = Depends(get_db),
):
    """Create the first Manager through Postman."""
    if not MANAGER_SETUP_CODE:
        raise HTTPException(
            status_code=500,
            detail="MANAGER_SETUP_CODE is missing from .env",
        )

    if not hmac.compare_digest(data.setup_code, MANAGER_SETUP_CODE):
        raise HTTPException(status_code=403, detail="Invalid setup code")

    if db.query(User).filter(User.role == "Manager").first():
        raise HTTPException(status_code=409, detail="Manager already exists")

    email = data.email.lower().strip()

    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Email already registered")

    manager = User(
        full_name=data.full_name.strip(),
        email=email,
        password_hash=hash_password(data.password),
        role="Manager",
        status="Active",
    )

    db.add(manager)
    db.commit()
    db.refresh(manager)

    return {
        "message": "Manager created successfully",
        "id": manager.id,
        "email": manager.email,
    }


@app.post("/register/customer", status_code=201)
def register_customer(
    data: CustomerRegisterSchema,
    db: Session = Depends(get_db),
):
    """Register a Customer with immediate access."""
    email = data.email.lower().strip()

    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Email already registered")

    customer = User(
        full_name=data.full_name.strip(),
        email=email,
        password_hash=hash_password(data.password),
        role="Customer",
        status="Active",
    )

    db.add(customer)
    db.commit()
    db.refresh(customer)

    return {
        "message": "Customer account created successfully",
        "user_id": customer.id,
    }


@app.post("/register/dealer", status_code=201)
def register_dealer(
    data: DealerRegisterSchema,
    db: Session = Depends(get_db),
):
    """Submit a Dealer application for Manager review."""
    email = data.business_email.lower().strip()

    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Email already registered")

    dealer_user = User(
        full_name=data.representative_name.strip(),
        email=email,
        password_hash=hash_password(data.password),
        role="Dealer",
        status="Pending",
    )

    db.add(dealer_user)
    db.flush()

    dealer_profile = Dealer(
        user_id=dealer_user.id,
        business_name=data.business_name.strip(),
        business_email=email,
        phone=data.phone.strip(),
        city=data.city.strip(),
        address=data.address.strip(),
        gst_number=data.gst_number.strip() if data.gst_number else None,
        verification_status="Pending",
    )

    db.add(dealer_profile)
    db.commit()

    return {
        "message": "Dealer application submitted successfully",
        "dealer_id": dealer_user.id,
        "status": "Pending",
    }


@app.post("/login")
def login(
    data: LoginSchema,
    db: Session = Depends(get_db),
):
    """Log in an active Customer, approved Dealer, or Manager."""
    email = data.email.lower().strip()
    user = db.query(User).filter(User.email == email).first()

    if not user or not verify_password(data.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    if user.role == "Dealer" and user.status == "Pending":
        raise HTTPException(
            status_code=403,
            detail="Your dealer application is under review",
        )

    if user.status == "Rejected":
        raise HTTPException(
            status_code=403,
            detail="Your dealer application was not approved",
        )

    if user.status != "Active":
        raise HTTPException(status_code=403, detail="Account is not active")

    token = create_access_token(user)

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "name": user.full_name,
            "email": user.email,
            "role": user.role,
        },
    }


@app.get("/me")
def my_profile(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "name": current_user.full_name,
        "email": current_user.email,
        "role": current_user.role,
        "status": current_user.status,
    }


# ---------------------------------------------------------
# Manager APIs
# ---------------------------------------------------------

@app.get("/manager/dealers/pending")
def pending_dealers(
    manager: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    records = (
        db.query(User, Dealer)
        .join(Dealer, Dealer.user_id == User.id)
        .filter(User.role == "Dealer", User.status == "Pending")
        .order_by(User.created_at.desc())
        .all()
    )

    return [
        {
            "dealer_id": user.id,
            "representative_name": user.full_name,
            "business_name": dealer.business_name,
            "business_email": dealer.business_email,
            "phone": dealer.phone,
            "city": dealer.city,
            "address": dealer.address,
            "gst_number": dealer.gst_number,
            "submitted_at": user.created_at,
        }
        for user, dealer in records
    ]


def review_dealer(
    dealer_id: int,
    decision: str,
    manager: User,
    db: Session,
):
    dealer_user = (
        db.query(User)
        .filter(User.id == dealer_id, User.role == "Dealer")
        .first()
    )

    if not dealer_user:
        raise HTTPException(status_code=404, detail="Dealer not found")

    if dealer_user.status != "Pending":
        raise HTTPException(
            status_code=409,
            detail="Dealer has already been reviewed",
        )

    dealer_profile = (
        db.query(Dealer)
        .filter(Dealer.user_id == dealer_id)
        .first()
    )

    if not dealer_profile:
        raise HTTPException(status_code=404, detail="Dealer profile not found")

    dealer_user.status = "Active" if decision == "Approved" else "Rejected"
    dealer_profile.verification_status = decision
    dealer_profile.reviewed_by = manager.id
    dealer_profile.reviewed_at = datetime.utcnow()

    db.commit()

    return {
        "message": f"Dealer {decision.lower()} successfully",
        "dealer_id": dealer_id,
        "status": dealer_user.status,
    }


@app.put("/manager/dealers/{dealer_id}/approve")
def approve_dealer(
    dealer_id: int,
    manager: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    return review_dealer(dealer_id, "Approved", manager, db)


@app.put("/manager/dealers/{dealer_id}/reject")
def reject_dealer(
    dealer_id: int,
    manager: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    return review_dealer(dealer_id, "Rejected", manager, db)


@app.get("/manager/summary")
def manager_summary(
    manager: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    return {
        "customers": db.query(User).filter(User.role == "Customer").count(),
        "approved_dealers": db.query(User).filter(
            User.role == "Dealer",
            User.status == "Active",
        ).count(),
        "pending_dealers": db.query(User).filter(
            User.role == "Dealer",
            User.status == "Pending",
        ).count(),
        "active_listings": db.query(VehicleListing).filter(
            VehicleListing.status == "Available"
        ).count(),
        "valuations": db.query(PredictionHistory).count(),
    }


# ---------------------------------------------------------
# Valuation APIs
# ---------------------------------------------------------

@app.post("/predict")
def predict_price(
    data: VehiclePredictionSchema,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    recommended_price = predict_vehicle_price(data)

    record = PredictionHistory(
        user_id=current_user.id,
        name=data.name,
        year=data.year,
        km_driven=data.km_driven,
        fuel=data.fuel,
        seller_type=data.seller_type,
        transmission=data.transmission,
        owner=data.owner,
        mileage=data.mileage,
        engine=data.engine,
        max_power=data.max_power,
        torque=data.torque,
        seats=data.seats,
        predicted_price=recommended_price,
    )

    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "prediction_id": record.id,
        "predicted_price": round(recommended_price, 2),
        "currency": "INR",
    }


@app.get("/history")
def prediction_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(PredictionHistory)

    if current_user.role != "Manager":
        query = query.filter(PredictionHistory.user_id == current_user.id)

    rows = query.order_by(PredictionHistory.created_at.desc()).all()

    return [
        {
            "id": row.id,
            "name": row.name,
            "year": row.year,
            "fuel": row.fuel,
            "transmission": row.transmission,
            "km_driven": row.km_driven,
            "predicted_price": row.predicted_price,
            "created_at": row.created_at,
        }
        for row in rows
    ]


# ---------------------------------------------------------
# Dealer inventory APIs
# ---------------------------------------------------------

@app.post("/dealer/listings", status_code=201)
def create_listing(
    data: ListingCreateSchema,
    dealer: User = Depends(require_dealer),
    db: Session = Depends(get_db),
):
    """
    Add a car for sale.

    The model calculates a recommended price. If listing_price is not
    supplied, the recommended price becomes the listing price.
    """
    recommended_price = predict_vehicle_price(data)

    listing = VehicleListing(
        dealer_id=dealer.id,
        name=data.name,
        year=data.year,
        km_driven=data.km_driven,
        fuel=data.fuel,
        seller_type=data.seller_type,
        transmission=data.transmission,
        owner=data.owner,
        mileage=data.mileage,
        engine=data.engine,
        max_power=data.max_power,
        torque=data.torque,
        seats=data.seats,
        predicted_price=recommended_price,
        listing_price=data.listing_price or recommended_price,
        color=data.color,
        city=data.city.strip(),
        registration_number=data.registration_number,
        condition=data.condition,
        description=data.description,
        image_url=data.image_url,
        status="Available",
    )

    db.add(listing)
    db.commit()
    db.refresh(listing)

    return {
        "message": "Vehicle listed successfully",
        "listing": listing_to_dict(listing, db),
    }


@app.get("/dealer/listings")
def my_dealer_listings(
    dealer: User = Depends(require_dealer),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(VehicleListing)
        .filter(VehicleListing.dealer_id == dealer.id)
        .order_by(VehicleListing.created_at.desc())
        .all()
    )

    return [listing_to_dict(row, db) for row in rows]


@app.put("/dealer/listings/{listing_id}")
def update_listing(
    listing_id: int,
    data: ListingUpdateSchema,
    dealer: User = Depends(require_dealer),
    db: Session = Depends(get_db),
):
    listing = (
        db.query(VehicleListing)
        .filter(
            VehicleListing.id == listing_id,
            VehicleListing.dealer_id == dealer.id,
        )
        .first()
    )

    if not listing:
        raise HTTPException(status_code=404, detail="Listing not found")

    updates = data.model_dump(exclude_unset=True)

    if "status" in updates:
        allowed_statuses = {"Available", "Reserved", "Sold"}

        if updates["status"] not in allowed_statuses:
            raise HTTPException(
                status_code=422,
                detail="Status must be Available, Reserved, or Sold",
            )

    for field, value in updates.items():
        setattr(listing, field, value)

    listing.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(listing)

    return {
        "message": "Listing updated successfully",
        "listing": listing_to_dict(listing, db),
    }


@app.delete("/dealer/listings/{listing_id}")
def delete_listing(
    listing_id: int,
    dealer: User = Depends(require_dealer),
    db: Session = Depends(get_db),
):
    listing = (
        db.query(VehicleListing)
        .filter(
            VehicleListing.id == listing_id,
            VehicleListing.dealer_id == dealer.id,
        )
        .first()
    )

    if not listing:
        raise HTTPException(status_code=404, detail="Listing not found")

    db.delete(listing)
    db.commit()

    return {"message": "Listing deleted successfully"}


@app.get("/dealer/summary")
def dealer_summary(
    dealer: User = Depends(require_dealer),
    db: Session = Depends(get_db),
):
    listings = db.query(VehicleListing).filter(
        VehicleListing.dealer_id == dealer.id
    )

    available = listings.filter(
        VehicleListing.status == "Available"
    ).count()

    sold = listings.filter(VehicleListing.status == "Sold").count()

    total_value = sum(
        row.listing_price
        for row in listings.filter(
            VehicleListing.status == "Available"
        ).all()
    )

    return {
        "total_listings": listings.count(),
        "available": available,
        "sold": sold,
        "inventory_value": round(total_value, 2),
    }


# ---------------------------------------------------------
# Public marketplace APIs
# ---------------------------------------------------------

@app.get("/cars")
def browse_cars(
    search: str | None = Query(default=None),
    fuel: str | None = Query(default=None),
    transmission: str | None = Query(default=None),
    city: str | None = Query(default=None),
    max_price: float | None = Query(default=None, gt=0),
    db: Session = Depends(get_db),
):
    """Browse available Dealer listings without logging in."""
    query = db.query(VehicleListing).filter(
        VehicleListing.status == "Available"
    )

    if search:
        query = query.filter(VehicleListing.name.ilike(f"%{search}%"))

    if fuel:
        query = query.filter(VehicleListing.fuel == fuel)

    if transmission:
        query = query.filter(VehicleListing.transmission == transmission)

    if city:
        query = query.filter(VehicleListing.city.ilike(f"%{city}%"))

    if max_price is not None:
        query = query.filter(VehicleListing.listing_price <= max_price)

    rows = query.order_by(VehicleListing.created_at.desc()).all()

    return [listing_to_dict(row, db) for row in rows]


@app.get("/cars/{listing_id}")
def car_details(
    listing_id: int,
    db: Session = Depends(get_db),
):
    listing = (
        db.query(VehicleListing)
        .filter(VehicleListing.id == listing_id)
        .first()
    )

    if not listing:
        raise HTTPException(status_code=404, detail="Car listing not found")

    return listing_to_dict(listing, db)


# ---------------------------------------------------------
# Customer purchase-request APIs
# ---------------------------------------------------------

@app.post("/cars/{listing_id}/purchase-requests", status_code=201)
def create_purchase_request(
    listing_id: int,
    data: PurchaseRequestCreateSchema,
    customer: User = Depends(require_customer),
    db: Session = Depends(get_db),
):
    """
    Submit a request to buy an available car.

    The request is sent to the Dealer who owns the listing.
    Duplicate active requests for the same Customer and car are blocked.
    """
    listing = (
        db.query(VehicleListing)
        .filter(VehicleListing.id == listing_id)
        .first()
    )

    if not listing:
        raise HTTPException(status_code=404, detail="Car listing not found")

    if listing.status != "Available":
        raise HTTPException(
            status_code=409,
            detail="This car is no longer available",
        )

    existing_request = (
        db.query(PurchaseRequest)
        .filter(
            PurchaseRequest.listing_id == listing_id,
            PurchaseRequest.customer_id == customer.id,
            PurchaseRequest.status.in_(["Pending", "Contacted", "Accepted"]),
        )
        .first()
    )

    if existing_request:
        raise HTTPException(
            status_code=409,
            detail="You already have an active request for this car",
        )

    request_record = PurchaseRequest(
        listing_id=listing.id,
        customer_id=customer.id,
        dealer_id=listing.dealer_id,
        customer_name=customer.full_name,
        customer_email=customer.email,
        phone=data.phone.strip(),
        message=data.message.strip() if data.message else None,
        status="Pending",
    )

    db.add(request_record)
    db.commit()
    db.refresh(request_record)

    return {
        "message": "Purchase request sent to the Dealer",
        "request_id": request_record.id,
        "status": request_record.status,
    }


@app.get("/customer/purchase-requests")
def customer_purchase_requests(
    customer: User = Depends(require_customer),
    db: Session = Depends(get_db),
):
    """Return the logged-in Customer's car purchase requests."""
    records = (
        db.query(PurchaseRequest, VehicleListing)
        .join(
            VehicleListing,
            VehicleListing.id == PurchaseRequest.listing_id,
        )
        .filter(PurchaseRequest.customer_id == customer.id)
        .order_by(PurchaseRequest.created_at.desc())
        .all()
    )

    return [
        {
            "request_id": request_record.id,
            "listing_id": listing.id,
            "car_name": listing.name,
            "year": listing.year,
            "listing_price": listing.listing_price,
            "city": listing.city,
            "status": request_record.status,
            "created_at": request_record.created_at,
        }
        for request_record, listing in records
    ]


@app.put("/customer/purchase-requests/{request_id}/cancel")
def cancel_purchase_request(
    request_id: int,
    customer: User = Depends(require_customer),
    db: Session = Depends(get_db),
):
    """Allow a Customer to cancel a pending or contacted request."""
    request_record = (
        db.query(PurchaseRequest)
        .filter(
            PurchaseRequest.id == request_id,
            PurchaseRequest.customer_id == customer.id,
        )
        .first()
    )

    if not request_record:
        raise HTTPException(status_code=404, detail="Purchase request not found")

    if request_record.status not in {"Pending", "Contacted"}:
        raise HTTPException(
            status_code=409,
            detail="This purchase request can no longer be cancelled",
        )

    request_record.status = "Cancelled"
    request_record.updated_at = datetime.utcnow()
    db.commit()

    return {"message": "Purchase request cancelled successfully"}


# ---------------------------------------------------------
# Dealer purchase-request APIs
# ---------------------------------------------------------

@app.get("/dealer/purchase-requests")
def dealer_purchase_requests(
    dealer: User = Depends(require_dealer),
    db: Session = Depends(get_db),
):
    """Return purchase requests received for this Dealer's cars."""
    records = (
        db.query(PurchaseRequest, VehicleListing)
        .join(
            VehicleListing,
            VehicleListing.id == PurchaseRequest.listing_id,
        )
        .filter(PurchaseRequest.dealer_id == dealer.id)
        .order_by(PurchaseRequest.created_at.desc())
        .all()
    )

    return [
        {
            "request_id": request_record.id,
            "listing_id": listing.id,
            "car_name": listing.name,
            "year": listing.year,
            "listing_price": listing.listing_price,
            "customer_name": request_record.customer_name,
            "customer_email": request_record.customer_email,
            "phone": request_record.phone,
            "message": request_record.message,
            "status": request_record.status,
            "created_at": request_record.created_at,
        }
        for request_record, listing in records
    ]


@app.put("/dealer/purchase-requests/{request_id}")
def update_purchase_request(
    request_id: int,
    data: PurchaseRequestUpdateSchema,
    dealer: User = Depends(require_dealer),
    db: Session = Depends(get_db),
):
    """
    Update a request to Contacted, Accepted, or Rejected.

    Accepting a request marks the car as Reserved.
    """
    allowed_statuses = {"Contacted", "Accepted", "Rejected"}

    if data.status not in allowed_statuses:
        raise HTTPException(
            status_code=422,
            detail="Status must be Contacted, Accepted, or Rejected",
        )

    request_record = (
        db.query(PurchaseRequest)
        .filter(
            PurchaseRequest.id == request_id,
            PurchaseRequest.dealer_id == dealer.id,
        )
        .first()
    )

    if not request_record:
        raise HTTPException(status_code=404, detail="Purchase request not found")

    if request_record.status in {"Cancelled", "Rejected"}:
        raise HTTPException(
            status_code=409,
            detail="This request is already closed",
        )

    listing = (
        db.query(VehicleListing)
        .filter(
            VehicleListing.id == request_record.listing_id,
            VehicleListing.dealer_id == dealer.id,
        )
        .first()
    )

    request_record.status = data.status
    request_record.updated_at = datetime.utcnow()

    if listing and data.status == "Accepted":
        listing.status = "Reserved"
        listing.updated_at = datetime.utcnow()

    db.commit()

    return {
        "message": "Purchase request updated successfully",
        "request_id": request_record.id,
        "status": request_record.status,
    }
