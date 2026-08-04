from datetime import datetime

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text

from database import Base


class User(Base):
    """Stores Customer, Dealer, and Manager accounts."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(180), unique=True, index=True, nullable=False)
    password_hash = Column(Text, nullable=False)

    # Customer, Dealer, or Manager
    role = Column(String(20), nullable=False, default="Customer")

    # Active, Pending, or Rejected
    status = Column(String(20), nullable=False, default="Active")

    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


class Dealer(Base):
    """Stores additional business information for Dealer accounts."""

    __tablename__ = "dealers"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True, nullable=False)

    business_name = Column(String(160), nullable=False)
    business_email = Column(String(180), nullable=False)
    phone = Column(String(30), nullable=False)
    city = Column(String(100), nullable=False)
    address = Column(Text, nullable=False)
    gst_number = Column(String(30), nullable=True)

    # Pending, Approved, or Rejected
    verification_status = Column(String(20), nullable=False, default="Pending")

    # Manager user ID that reviewed this application
    reviewed_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)


class PredictionHistory(Base):
    """Stores each vehicle valuation made by a logged-in user."""

    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    name = Column(String(220), nullable=False)
    year = Column(Integer, nullable=False)
    km_driven = Column(Float, nullable=False)
    fuel = Column(String(30), nullable=False)
    seller_type = Column(String(40), nullable=False)
    transmission = Column(String(30), nullable=False)
    owner = Column(String(40), nullable=False)
    mileage = Column(Float, nullable=False)
    engine = Column(Float, nullable=False)
    max_power = Column(Float, nullable=False)
    torque = Column(Float, nullable=False)
    seats = Column(Integer, nullable=False)

    predicted_price = Column(Float, nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


class VehicleListing(Base):
    """
    Stores cars added for sale by approved Dealers.

    The ML model supplies a recommended price, while the Dealer chooses
    the final listing price.
    """

    __tablename__ = "vehicle_listings"

    id = Column(Integer, primary_key=True, index=True)
    dealer_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    name = Column(String(220), nullable=False)
    year = Column(Integer, nullable=False)
    km_driven = Column(Float, nullable=False)
    fuel = Column(String(30), nullable=False)
    seller_type = Column(String(40), nullable=False)
    transmission = Column(String(30), nullable=False)
    owner = Column(String(40), nullable=False)
    mileage = Column(Float, nullable=False)
    engine = Column(Float, nullable=False)
    max_power = Column(Float, nullable=False)
    torque = Column(Float, nullable=False)
    seats = Column(Integer, nullable=False)

    predicted_price = Column(Float, nullable=False)
    listing_price = Column(Float, nullable=False)

    color = Column(String(50), nullable=True)
    city = Column(String(100), nullable=False)
    registration_number = Column(String(40), nullable=True)
    condition = Column(String(30), nullable=False, default="Good")
    description = Column(Text, nullable=True)
    image_url = Column(Text, nullable=True)

    # Available, Reserved, or Sold
    status = Column(String(20), nullable=False, default="Available")

    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(
        DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )


class PurchaseRequest(Base):
    """
    Stores a Customer's request to buy a listed car.

    This is an enquiry and purchase workflow, not an online payment.
    The Dealer can contact the Customer and update the request status.
    """

    __tablename__ = "purchase_requests"

    id = Column(Integer, primary_key=True, index=True)

    listing_id = Column(
        Integer,
        ForeignKey("vehicle_listings.id"),
        nullable=False,
    )

    customer_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
    )

    dealer_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
    )

    customer_name = Column(String(120), nullable=False)
    customer_email = Column(String(180), nullable=False)
    phone = Column(String(30), nullable=False)
    message = Column(Text, nullable=True)

    # Pending, Contacted, Accepted, Rejected, or Cancelled
    status = Column(String(20), nullable=False, default="Pending")

    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(
        DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )
