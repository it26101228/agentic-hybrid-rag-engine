import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api.main import app


class TestTechVaultAPI(unittest.TestCase):
    def test_health_returns_200_and_4_products(self) -> None:
        with TestClient(app) as client:
            res = client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["products_count"], 4)

    def test_blank_query_returns_422(self) -> None:
        with TestClient(app) as client:
            res = client.post("/chat", json={"query": "   "})
        self.assertEqual(res.status_code, 422)

    @patch("src.api.main.build_shop_agent", side_effect=ValueError("Missing key"))
    def test_missing_key_returns_401_without_leak(self, _mock_build: MagicMock) -> None:
        with TestClient(app) as client:
            res = client.post("/chat", json={"query": "price of mouse"})
        self.assertEqual(res.status_code, 401)
        self.assertNotIn("gsk_", res.text)

    @patch("src.api.main.build_shop_agent")
    def test_double_wrapped_json_is_sanitized(self, mock_build: MagicMock) -> None:
        fake_agent = MagicMock()
        fake_agent.run.return_value = '"{\\"answer\\": \\"Price is 118,000 LKR\\"}"'
        mock_build.return_value = fake_agent

        with TestClient(app) as client:
            res = client.post(
                "/chat",
                json={"query": "price of monitor"},
                headers={"X-Groq-Api-Key": "gsk_dummy_key"},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"answer": "Price is 118,000 LKR"})


if __name__ == "__main__":
    unittest.main()