import pandas as pd

data = pd.DataFrame(
    {
        "Color": ["Green", "Orange", "Green", "Green"],
        "Texture": ["Hard", "Hard", "Soft", "Hard"],
        "Label": ["Yes", "No", "Yes", "Yes"],
    }
)

hypothesis = ["Φ", "Φ"] # * (data.shape[1] - 1)

for i in range(len(data)):
    if data.loc[i, "Label"] == "Yes":
        for j in range(len(hypothesis)):
            if hypothesis[j] == "Φ":
                hypothesis[j] = data.iloc[i, j]
            elif hypothesis[j] != data.iloc[i, j]:
                hypothesis[j] = "?"

print("\n")
print("Final Hypothesis:", hypothesis)
print("\n")
