import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2, ResNet50, VGG16, EfficientNetB0
from tensorflow.keras import layers, models

# -----------------------------
# DATASET LOADING
# -----------------------------
IMG_SIZE = (64, 64)
BATCH_SIZE = 32

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_data = datagen.flow_from_directory(
    "dataset",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    "dataset",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# -----------------------------
# MODEL FUNCTION
# -----------------------------
def create_model(base_model):

    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(train_data.num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# -----------------------------
# CREATE MODELS
# -----------------------------
models_dict = {
    "MobileNetV2": MobileNetV2(weights='imagenet', include_top=False, input_shape=(64,64,3)),
    "ResNet50": ResNet50(weights='imagenet', include_top=False, input_shape=(64,64,3)),
    "VGG16": VGG16(weights='imagenet', include_top=False, input_shape=(64,64,3)),
    "EfficientNetB0": EfficientNetB0(weights='imagenet', include_top=False, input_shape=(64,64,3))
}

# -----------------------------
# TRAIN MODELS
# -----------------------------
results = {}

for name, base in models_dict.items():

    print(f"\nTraining {name}...\n")

    model = create_model(base)

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=5   # keep small for now
    )

    acc = max(history.history['val_accuracy'])
    results[name] = acc

# -----------------------------
# PRINT RESULTS
# -----------------------------
print("\nFinal Results:")
for model_name, accuracy in results.items():
    print(f"{model_name}: {accuracy*100:.2f}%")