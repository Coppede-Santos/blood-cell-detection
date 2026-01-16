from PIL import Image, ImageDraw
import matplotlib.pyplot as plt


def show_image_with_boxes(img_path, label_path):
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    with open(label_path) as f:
        for line in f:
            parts = line.split()
            cls = parts[0]

            x_min = float(parts[4])
            y_min = float(parts[5])
            x_max = float(parts[6])
            y_max = float(parts[7])

            draw.rectangle(
                [x_min, y_min, x_max, y_max],
                outline="red",
                width=2
            )

            draw.text(
                (x_min, max(0, y_min - 10)),
                cls,
                fill="red"
            )

    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.axis("off")
    plt.show()



show_image_with_boxes(
    "images/image-73.png",
    "labels/image-73.txt"
)
