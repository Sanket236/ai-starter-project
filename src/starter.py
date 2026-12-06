import numpy as np
import pandas as pd


def main():
    data = pd.DataFrame(
        {
            "sample_id": [1, 2, 3],
            "value": np.array([10, 20, 30]),
        }
    )
    print("Starter AI environment ready!")
    print(data)


if __name__ == "__main__":
    main()
