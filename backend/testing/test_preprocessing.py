from preprocessing.image_preprocessing import load_dataset

images, labels = load_dataset("dataset")

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("First 5 labels:", labels[:5])
