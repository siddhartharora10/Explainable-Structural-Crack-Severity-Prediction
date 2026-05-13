import cv2
import numpy as np

def compute_crack_ratio(binary_image):

    crack_pixels = np.sum(binary_image == 255)

    total_pixels = binary_image.shape[0] * binary_image.shape[1]

    crack_ratio = crack_pixels / total_pixels

    return crack_ratio


def compute_severity_score(
    crack_ratio,
    contour_count,
    contour_area
):

    score = (
        0.5 * crack_ratio
        + 0.0005 * contour_count
        + 0.00001 * contour_area
    )

    return score
