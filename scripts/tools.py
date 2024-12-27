

import cv2
import numpy as np
import os


# 读入一张图片，分辨率是W*H,将其转化为8张W/8 * H的图片
def split_image(image_path):
    image = cv2.imread(image_path)
    h, w, _ = image.shape
    assert w % 8 == 0
    images = []
    for i in range(8):
        images.append(image[:, i * w // 8: (i + 1) * w // 8])

    return images

# 图片的保存
def save_image(images, save_path):
    for i, image in enumerate(images):
        cv2.imwrite(os.path.join(save_path, f"{i}.png"), image)


#
if __name__ == '__main__':
    image_path = r"F:\test1\test3.png"
    images = split_image(image_path)
    save_image(images, "F:/test1")
    print("Done")