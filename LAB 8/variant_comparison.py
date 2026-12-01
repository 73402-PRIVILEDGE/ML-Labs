import matplotlib.pyplot as plt

models = [
    "Baseline",
    "Pruned",
    "Distilled",
    "Dynamic Quant",
    "Static Quant",
    "Pruned+Quant",
    "Distilled+Quant"
]

accuracy = [95, 93, 94, 92, 93, 91, 92]
latency = [50, 40, 35, 25, 20, 15, 18]

plt.scatter(latency, accuracy)

for i, txt in enumerate(models):
    plt.annotate(txt, (latency[i], accuracy[i]))

plt.xlabel("Latency (ms)")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy vs Latency")

plt.show()