from pydantic import BaseModel, ConfigDict, Field, field_validator


class ProductSchema(BaseModel):
    # Extra spaces at the start/end of strings get cleaned automatically
    # (Why: prevents "SKU-01 " failing when compared to "SKU-01")
    model_config = ConfigDict(str_strip_whitespace=True)

    sku: str = Field(min_length=1, max_length=50)
    name: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=80)
    price_lkr: float = Field(gt=0)
    stock_qty: int = Field(ge=0)

    @field_validator("sku")
    @classmethod
    def normalize_sku(cls, value: str) -> str:
        # Convert SKU to uppercase so 'tv-001' becomes 'TV-001'
        # (For what: keeps product codes uniform across searches and updates)
        cleaned = value.upper()
        if " " in cleaned:
            raise ValueError("SKU cannot contain spaces.")
        return cleaned