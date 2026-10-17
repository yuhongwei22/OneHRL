"""OneHRL degradation operators with the original parameters and operation order."""
import cv2
import numpy as np
from PIL import Image

def add_ir_gaussian_noise(image, mean=0, std=20):
    noise = np.random.normal(mean, std, image.shape)
    noisy_image = np.clip(image + noise, 0, 255).astype(np.uint8)
    return noisy_image

def add_ir_poisson_noise(image):
    noisy_image = np.random.poisson(image / 255.0 * 80) / 80 * 255
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image

def add_salt_and_pepper_noise(image, salt_prob=3e-06, pepper_prob=1e-06):
    noisy_image = np.copy(image)
    if len(image.shape) == 3:
        for c in range(image.shape[2]):
            salt_mask = np.random.rand(image.shape[0], image.shape[1]) < salt_prob
            pepper_mask = np.random.rand(image.shape[0], image.shape[1]) < pepper_prob
            noisy_image[salt_mask, c] = 255
            noisy_image[pepper_mask, c] = 0
    else:
        salt_mask = np.random.rand(*image.shape) < salt_prob
        pepper_mask = np.random.rand(*image.shape) < pepper_prob
        noisy_image[salt_mask] = 255
        noisy_image[pepper_mask] = 0
    return noisy_image

def add_ir_random_noise(image):
    image = image.convert('L')
    image = np.array(image)
    noisy_image_gaussian = add_ir_gaussian_noise(image)
    noisy_image_poisson = add_ir_poisson_noise(noisy_image_gaussian)
    noisy_image_salt_pepper = add_salt_and_pepper_noise(noisy_image_poisson)
    noisy_image_salt_pepper = np.stack([noisy_image_salt_pepper, noisy_image_salt_pepper, noisy_image_salt_pepper], axis=2)
    noisy_image_salt_pepper = Image.fromarray(noisy_image_salt_pepper)
    return noisy_image_salt_pepper

def add_stripe(image):
    image = np.array(image)
    image = image[:, :, ::-1]
    stdN_G = np.random.uniform(3, 5)
    noise_G = np.random.normal(0, stdN_G, image.shape)
    beta = np.random.uniform(3, 8)
    noise_col = np.random.normal(0, beta, image.shape[1])
    S_noise = np.tile(noise_col, (image.shape[0], 1))
    S_noise = np.stack([S_noise, S_noise, S_noise], axis=2)
    result = image + 1 * noise_G + 1 * S_noise
    result = np.uint8(np.clip(result, 0, 255))
    result = result[:, :, ::-1]
    result = Image.fromarray(result)
    return result

def blur_and_downsamp2x(hr_img):
    hr_img = np.array(hr_img)
    hr_img = hr_img[:, :, ::-1]
    hr_img_blurred = cv2.GaussianBlur(hr_img, (0, 0), 1, 1)
    lr_image_2x = cv2.resize(hr_img_blurred, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_CUBIC)
    lr_image_2x = cv2.resize(lr_image_2x, (hr_img.shape[1], hr_img.shape[0]), interpolation=cv2.INTER_CUBIC)
    lr_image_2x = lr_image_2x[:, :, ::-1]
    lr_image_2x = Image.fromarray(lr_image_2x)
    return lr_image_2x

def blur_and_downsamp4x(hr_img):
    hr_img = np.array(hr_img)
    hr_img = hr_img[:, :, ::-1]
    hr_img_blurred = cv2.GaussianBlur(hr_img, (0, 0), 1, 1)
    lr_image_4x = cv2.resize(hr_img_blurred, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_CUBIC)
    lr_image_4x = cv2.resize(lr_image_4x, (hr_img.shape[1], hr_img.shape[0]), interpolation=cv2.INTER_CUBIC)
    lr_image_4x = lr_image_4x[:, :, ::-1]
    lr_image_4x = Image.fromarray(lr_image_4x)
    return lr_image_4x

def add_haze_to_image(img):
    fog_image = Image.new('RGB', img.size, (255, 255, 255))
    blended_image = Image.blend(img, fog_image, 0.5)
    return blended_image

def get_noise(img, value=10):
    noise = np.random.uniform(0, 256, img.shape[0:2])
    v = value * 0.01
    noise[np.where(noise < 256 - v)] = 0
    k = np.array([[0, 0.1, 0], [0.1, 8, 0.1], [0, 0.1, 0]])
    noise = cv2.filter2D(noise, -1, k)
    return noise

def rain_blur(noise, length=10, angle=0, w=1):
    trans = cv2.getRotationMatrix2D((length / 2, length / 2), angle - 45, 1 - length / 100.0)
    dig = np.diag(np.ones(length))
    k = cv2.warpAffine(dig, trans, (length, length))
    k = cv2.GaussianBlur(k, (w, w), 0)
    blurred = cv2.filter2D(noise, -1, k)
    cv2.normalize(blurred, blurred, 0, 255, cv2.NORM_MINMAX)
    blurred = np.array(blurred, dtype=np.uint8)
    return blurred

def add_rain_to_image(img, alpha=0.9, beta=0.6, value=500, length=50, angle=-30, w=3):
    img = np.array(img)
    img = img[:, :, ::-1]
    noise = get_noise(img, value)
    rain = rain_blur(noise, length, angle, w)
    rain = np.expand_dims(rain, 2)
    rain = np.repeat(rain, 3, 2)
    result = cv2.addWeighted(img, alpha, rain, 1 - alpha, beta)
    result = result[:, :, ::-1]
    result = Image.fromarray(result)
    return result

def add_gaussian_noise(image, mean=0, std=10):
    noise = np.random.normal(mean, std, image.shape)
    noisy_image = np.clip(image + noise, 0, 255).astype(np.uint8)
    return noisy_image

def add_poisson_noise(image):
    value = np.random.randint(70, 91)
    noisy_image = np.random.poisson(image / 255.0 * value) / value * 255
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image

def add_random_noise(image):
    image = np.array(image)
    image = image[:, :, ::-1]
    noisy_image_gaussian = add_gaussian_noise(image)
    noisy_image_poisson = add_poisson_noise(noisy_image_gaussian)
    noisy_image_poisson = noisy_image_poisson[:, :, ::-1]
    noisy_image_poisson = Image.fromarray(noisy_image_poisson)
    return noisy_image_poisson
