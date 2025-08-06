import cv2
import numpy as np
from tkinter import filedialog, Tk, Button, Label, OptionMenu, StringVar
import threading

# ---------- FILTER FUNCTIONS (Custom Math) ----------
def manual_median_blur(gray_img, ksize=5):
    pad = ksize // 2
    padded = np.pad(gray_img, pad, mode='edge')
    blurred = np.zeros_like(gray_img)

    for i in range(gray_img.shape[0]):
        for j in range(gray_img.shape[1]):
            region = padded[i:i+ksize, j:j+ksize]
            median_val = np.median(region)
            blurred[i, j] = median_val
    return blurred.astype(np.uint8)

def manual_adaptive_threshold(gray_img, max_value=255, block_size=9, C=9):
    pad = block_size // 2
    padded = np.pad(gray_img, pad, mode='reflect')
    thresh_img = np.zeros_like(gray_img)

    for i in range(gray_img.shape[0]):
        for j in range(gray_img.shape[1]):
            region = padded[i:i+block_size, j:j+block_size]
            mean_val = np.mean(region)
            threshold = mean_val - C
            thresh_img[i, j] = max_value if gray_img[i, j] > threshold else 0
    return thresh_img

# ---------- FILTER APPLICATION FUNCTIONS ----------
def apply_cartoon(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply custom median blur
    gray_blur = manual_median_blur(gray, 5)

    # Apply custom adaptive threshold
    edges = manual_adaptive_threshold(gray_blur, 255, 9, 9)

    # Bilateral Filter (keep OpenCV version for speed)
    color = cv2.bilateralFilter(img, d=9, sigmaColor=250, sigmaSpace=250)

    # Combine edges with color
    cartoon = cv2.bitwise_and(color, color, mask=edges)
    return cartoon

def apply_pencil_sketch(img):
    gray, sketch = cv2.pencilSketch(img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return sketch

def apply_stylization(img):
    return cv2.stylization(img, sigma_s=60, sigma_r=0.6)

# ---------- GLOBAL VARIABLES ----------
img = None
output_img = None
webcam_on = False

# ---------- GUI FUNCTIONS ----------
def load_image():
    global img, output_img
    file_path = filedialog.askopenfilename()
    if file_path:
        img = cv2.imread(file_path)
        img = cv2.resize(img, (600, 600))
        output_img = img.copy()
        cv2.imshow("Original Image", img)

def save_image():
    if output_img is not None:
        save_path = filedialog.asksaveasfilename(defaultextension=".jpg")
        if save_path:
            cv2.imwrite(save_path, output_img)

def apply_filter():
    global output_img
    if img is None:
        return

    selected = selected_filter.get()
    if selected == "Cartoon":
        output_img = apply_cartoon(img)
    elif selected == "Pencil Sketch":
        output_img = apply_pencil_sketch(img)
    elif selected == "Stylization":
        output_img = apply_stylization(img)

    cv2.imshow(f"Filtered: {selected}", output_img)

def run_webcam():
    global webcam_on
    webcam_on = True
    cap = cv2.VideoCapture(0)
    while webcam_on:
        ret, frame = cap.read()
        if not ret:
            break

        cartoon_frame = apply_cartoon(cv2.resize(frame, (640, 480)))
        cv2.imshow("Live Cartoon Camera - Press 'q' to Quit", cartoon_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            webcam_on = False
            break

    cap.release()
    cv2.destroyAllWindows()

def toggle_webcam():
    if not webcam_on:
        threading.Thread(target=run_webcam).start()

# ---------- GUI SETUP ----------
root = Tk()
root.title("Cartoonify Me")
root.geometry("300x250")

Label(root, text="Choose a filter:").pack(pady=10)
selected_filter = StringVar()
selected_filter.set("Cartoon")
filter_menu = OptionMenu(root, selected_filter, "Cartoon", "Pencil Sketch", "Stylization")
filter_menu.pack()

Button(root, text="Load Image", command=load_image).pack(pady=5)
Button(root, text="Apply Filter", command=apply_filter).pack(pady=5)
Button(root, text="Save Image", command=save_image).pack(pady=5)
Button(root, text="Live Webcam Cartoon", command=toggle_webcam).pack(pady=10)

root.mainloop()
