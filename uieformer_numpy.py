from PIL import Image, ImageEnhance
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim


def detect_issues(image_path):

    issues = []
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if cv2.Laplacian(gray, cv2.CV_64F).var() < 100:
        issues.append("Blurry Image")

    if gray.std() < 40:
        issues.append("Low Contrast")

    noise = np.mean(np.abs(gray - cv2.GaussianBlur(gray, (5, 5), 0)))
    if noise > 25:
        issues.append("High Noise")

    b, g, r = cv2.split(img)
    if np.mean(g) > np.mean(r) + 15:
        issues.append("Green Color Cast")

    if not issues:
        issues.append("No Major Defects Detected")

    return issues


def calculate_metrics(img1, img2):

    mse = np.mean((img1 - img2) ** 2)

    if mse == 0:
        psnr = 100
    else:
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))

    ssim_score = ssim(img1, img2, multichannel=True)

    return round(mse, 2), round(psnr, 2), round(ssim_score * 100, 2)


def plot_graph(image, path):

    plt.figure()

    for i in range(3):
        hist = cv2.calcHist([image], [i], None, [256], [0, 256])
        plt.plot(hist)

    plt.title("Graph Analysis")
    plt.xlabel("Pixel Value")
    plt.ylabel("Frequency")
    plt.savefig(path)
    plt.close()


def enhance_image(input_path, output_path):

    issues = detect_issues(input_path)

    image = Image.open(input_path).convert("RGB")
    image = ImageEnhance.Color(image).enhance(1.5)
    enhanced = ImageEnhance.Sharpness(image).enhance(2.0)

    enhanced.save(output_path)

    img1 = cv2.imread(input_path)
    img2 = cv2.imread(output_path)

    img1 = cv2.resize(img1, (256, 256))
    img2 = cv2.resize(img2, (256, 256))

    mse, psnr, ssim_score = calculate_metrics(img1, img2)

    hist_path = "static/output/Graph.png"
    plot_graph(img2, hist_path)

    return ssim_score, issues, mse, psnr, hist_path
