# Import the base class for data shapes, and Field for rules about each value.
from pydantic import BaseModel, Field


# Define the shape of the data sent when someone creates an account.
class RegisterIn(BaseModel):
    # The name must be 1 to 100 characters.
    name: str = Field(min_length=1, max_length=100)
    # The email must be 3 to 254 characters.
    email: str = Field(min_length=3, max_length=254)
    # The password must be 12 to 200 characters.
    password: str = Field(min_length=12, max_length=200)
    # Whether to stay logged in; the default is no.
    remember: bool = False


# Define the shape of the data sent when someone logs in.
class LoginIn(BaseModel):
    # The email must be 1 to 254 characters.
    email: str = Field(min_length=1, max_length=254)
    # The password must be 1 to 200 characters.
    password: str = Field(min_length=1, max_length=200)
    # Whether to stay logged in; the default is no.
    remember: bool = False


# Define the shape of an account sent back to the browser.
class AccountOut(BaseModel):
    # The email of the account.
    email: str
    # The name of the account.
    name: str


# Define the answer sent after logging out.
class LogoutOut(BaseModel):
    # True when the person was logged out.
    logged_out: bool
