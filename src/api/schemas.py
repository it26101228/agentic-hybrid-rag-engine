from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ChatRequest(BaseModel):
    # Remove extra spaces at the start/end so "   " becomes "" and gets blocked
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=1, max_length=1000)


class ChatResponse(BaseModel):
    answer: str


class HealthResponse(BaseModel):
    status: str
    mode: str
    products_count: int


if __name__ == "__main__":
    # 1. Valid request test
    valid_req = ChatRequest(query="  What is the price of LAP-001?  ")
    print("Valid query:", repr(valid_req.query))

    # 2. Blank request bouncer test
    try:
        ChatRequest(query="   ")
    except ValidationError as e:
        print("Bouncer caught blank query:", type(e).__name__)