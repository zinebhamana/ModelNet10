
import matplotlib.pyplot as plt
import numpy as np
import os

# ==========================================
# 1. TRAINING DATA
# ==========================================

epochs = np.arange(1, 21)

train_losses = [
    0.9792, 0.5969, 0.4941, 0.3827, 0.3494,
    0.3288, 0.3205, 0.2525, 0.2566, 0.2456,
    0.2646, 0.2190, 0.2201, 0.1771, 0.2186,
    0.1859, 0.1920, 0.1705, 0.1738, 0.1799
]

test_losses = [
    0.7763, 0.5391, 0.5827, 0.4391, 0.5683,
    0.4528, 0.2955, 0.3698, 0.3439, 0.3332,
    0.3052, 0.3284, 0.2922, 0.2717, 0.4146,
    0.3149, 0.2905, 0.3315, 0.2673, 0.2630
]

train_accuracies = [
    69.25, 81.63, 84.44, 87.42, 88.45,
    89.58, 89.51, 91.67, 91.37, 91.29,
    90.94, 92.52, 92.27, 93.47, 92.75,
    93.45, 93.32, 94.20, 93.83, 94.18
]

test_accuracies = [
    72.25, 78.30, 78.63, 83.81, 78.30,
    84.36, 90.20, 86.12, 88.44, 86.01,
    88.66, 88.55, 90.31, 90.20, 85.13,
    89.32, 89.98, 87.67, 91.19, 90.53
]

# ==========================================
# 2. CREATE OUTPUT FOLDER
# ==========================================

output_dir = "training_results"
os.makedirs(output_dir, exist_ok=True)

# Find best test accuracy
best_accuracy = max(test_accuracies)
best_epoch = test_accuracies.index(best_accuracy) + 1

print("Best Test Accuracy:", best_accuracy, "%")
print("Best Epoch:", best_epoch)

# ==========================================
# 3. LOSS CURVE
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    epochs, train_losses,
    color='blue',
    marker='o',
    linewidth=2,
    label='Train Loss'
)

plt.plot(
    epochs, test_losses,
    color='green',
    marker='s',
    linewidth=2,
    label='Test Loss'
)

# Highlight minimum test loss
best_loss = min(test_losses)
best_loss_epoch = test_losses.index(best_loss) + 1

plt.scatter(
    best_loss_epoch, best_loss,
    color='red',
    marker='*',
    s=300,
    edgecolors='black',
    zorder=5,
    label='Best Test Loss'
)

plt.annotate(
    f'{best_loss:.4f} (Epoch {best_loss_epoch})',
    xy=(best_loss_epoch, best_loss),
    xytext=(best_loss_epoch + 1, best_loss + 0.12),
    color='red',
    fontsize=10,
    fontweight='bold',
    arrowprops=dict(arrowstyle='->', color='red')
)

plt.title("PointNet - Training and Testing Loss", fontsize=14)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(epochs)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "loss_curve.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ==========================================
# 4. ACCURACY CURVE
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    epochs, train_accuracies,
    color='blue',
    marker='o',
    linewidth=2,
    label='Train Accuracy'
)

plt.plot(
    epochs, test_accuracies,
    color='green',
    marker='s',
    linewidth=2,
    label='Test Accuracy'
)

# Highlight best test accuracy
plt.scatter(
    best_epoch, best_accuracy,
    color='red',
    marker='*',
    s=300,
    edgecolors='black',
    zorder=5,
    label='Best Test Accuracy'
)

plt.annotate(
    f'Best = {best_accuracy:.2f}%\nEpoch {best_epoch}',
    xy=(best_epoch, best_accuracy),
    xytext=(best_epoch - 5, best_accuracy - 8),
    color='red',
    fontsize=11,
    fontweight='bold',
    arrowprops=dict(arrowstyle='->', color='red')
)

plt.title("PointNet - Training and Testing Accuracy", fontsize=14)
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.xticks(epochs)
plt.ylim(0, 100)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "accuracy_curve.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ==========================================
# 5. COMBINED LOSS AND ACCURACY GRAPHS
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# -------- LOSS --------

axes[0].plot(
    epochs, train_losses,
    color='blue',
    marker='o',
    linewidth=2,
    label='Train Loss'
)

axes[0].plot(
    epochs, test_losses,
    color='green',
    marker='s',
    linewidth=2,
    label='Test Loss'
)

# Highlight minimum test loss
axes[0].scatter(
    best_loss_epoch, best_loss,
    color='red',
    marker='*',
    s=300,
    edgecolors='black',
    zorder=5,
    label='Best Test Loss'
)

axes[0].annotate(
    f'{best_loss:.4f} (Epoch {best_loss_epoch})',
    xy=(best_loss_epoch, best_loss),
    xytext=(best_loss_epoch + 1, best_loss + 0.12),
    color='red',
    fontsize=10,
    fontweight='bold',
    arrowprops=dict(arrowstyle='->', color='red')
)

axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].set_xticks(epochs)
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend()

# -------- ACCURACY --------

axes[1].plot(
    epochs, train_accuracies,
    color='blue',
    marker='o',
    linewidth=2,
    label='Train Accuracy'
)

axes[1].plot(
    epochs, test_accuracies,
    color='green',
    marker='s',
    linewidth=2,
    label='Test Accuracy'
)

# Highlight best test accuracy
axes[1].scatter(
    best_epoch, best_accuracy,
    color='red',
    marker='*',
    s=300,
    edgecolors='black',
    zorder=5,
    label='Best Test Accuracy'
)

axes[1].annotate(
    f'Best = {best_accuracy:.2f}%\nEpoch {best_epoch}',
    xy=(best_epoch, best_accuracy),
    xytext=(best_epoch - 5, best_accuracy - 8),
    color='red',
    fontsize=10,
    fontweight='bold',
    arrowprops=dict(arrowstyle='->', color='red')
)

axes[1].set_title("Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_xticks(epochs)
axes[1].set_ylim(0, 100)
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend()

fig.suptitle("PointNet - Training Results", fontsize=16)
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "training_curves.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ==========================================
# 6. SAVE RESULTS SUMMARY
# ==========================================

print("\n========== TRAINING RESULTS ==========")
print(f"Best Test Accuracy : {best_accuracy:.2f}%")
print(f"Best Accuracy Epoch: {best_epoch}")
print(f"Best Test Loss     : {best_loss:.4f}")
print(f"Best Loss Epoch    : {best_loss_epoch}")
print("======================================")

print("\nAll graphs saved successfully!")
print("Output folder:", os.path.abspath(output_dir))

print("\nGenerated files:")
print("- loss_curve.png")
print("- accuracy_curve.png")
print("- training_curves.png")
