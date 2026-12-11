import os
import urllib.error
import urllib.request

from dotenv import load_dotenv
from config import PROJECT_DIR


if __name__ == "__main__":

    load_dotenv(PROJECT_DIR / ".env")
    url = os.environ["EVALUATION_URL"]

    with open(PROJECT_DIR / "model.onnx", "rb") as f:
        request = urllib.request.Request(url, data=f.read(), method="POST", headers={"User-Agent": "ZPO-Project1/1.0"})

    try:
        print(urllib.request.urlopen(request, timeout=300).read().decode())
    except urllib.error.HTTPError as error:
        print(error.read().decode())