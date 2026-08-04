from pydantic import BaseModel, EmailStr, Field


class CustomerRegisterSchema(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class DealerRegisterSchema(BaseModel):
    representative_name: str = Field(min_length=2, max_length=120)
    business_name: str = Field(min_length=2, max_length=160)
    business_email: EmailStr
    phone: str = Field(min_length=7, max_length=30)
    city: str = Field(min_length=2, max_length=100)
    address: str = Field(min_length=5, max_length=500)
    gst_number: str | None = Field(default=None, max_length=30)
    password: str = Field(min_length=8, max_length=128)


class LoginSchema(BaseModel):
    email: EmailStr
    password: str


class ManagerCreateSchema(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    setup_code: str = Field(min_length=1, max_length=200)


class VehiclePredictionSchema(BaseModel):
    name: str
    year: int = Field(ge=1980, le=2030)
    km_driven: float = Field(ge=0, le=2_000_000)
    fuel: str
    seller_type: str
    transmission: str
    owner: str
    mileage: float = Field(gt=0, le=100)
    engine: float = Field(gt=0, le=10_000)
    max_power: float = Field(gt=0, le=2_000)
    torque: float = Field(gt=0, le=5_000)
    seats: int = Field(ge=2, le=20)


class ListingCreateSchema(VehiclePredictionSchema):
    listing_price: float | None = Field(default=None, gt=0)
    color: str | None = Field(default=None, max_length=50)
    city: str = Field(min_length=2, max_length=100)
    registration_number: str | None = Field(default=None, max_length=40)
    condition: str = Field(default="Good", max_length=30)
    description: str | None = Field(default=None, max_length=2000)
    image_url: str | None = Field(default=None, max_length=1000)


class ListingUpdateSchema(BaseModel):
    listing_price: float | None = Field(default=None, gt=0)
    color: str | None = Field(default=None, max_length=50)
    city: str | None = Field(default=None, min_length=2, max_length=100)
    condition: str | None = Field(default=None, max_length=30)
    description: str | None = Field(default=None, max_length=2000)
    image_url: str | None = Field(default=None, max_length=1000)
    status: str | None = Field(default=None, max_length=20)


class PurchaseRequestCreateSchema(BaseModel):
    """Customer contact details for requesting to buy a listed car."""

    phone: str = Field(min_length=7, max_length=30)
    message: str | None = Field(default=None, max_length=1000)


class PurchaseRequestUpdateSchema(BaseModel):
    """Dealer action on a Customer purchase request."""

    status: str = Field(min_length=1, max_length=20)
