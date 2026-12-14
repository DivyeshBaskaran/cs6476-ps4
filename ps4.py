"""Problem Set 4: Motion Detection"""

import cv2
import numpy as np


# Utility function
def read_video(video_file, show=False):
    """Reads a video file and outputs a list of consecuative frames
  Args:
      image (string): Video file path
      show (bool):    Visualize the input video. WARNING doesn't work in
                      notebooks
  Returns:
      list(numpy.ndarray): list of frames
  """
    frames = []
    cap = cv2.VideoCapture(video_file)
    while (cap.isOpened()):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

        # Opens a new window and displays the input
        if show:
            cv2.imshow("input", frame)
            # Frames are read by intervals of 1 millisecond. The
            # programs breaks out of the while loop when the
            # user presses the 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # The following frees up resources and
    # closes all windows
    cap.release()
    if show:
        cv2.destroyAllWindows()
    return frames
    
def normalize_and_scale(image_in, scale_range=(0, 255)):
    """Normalizes and scales an image to a given range [0, 255].

    Utility function. There is no need to modify it.

    Args:
        image_in (numpy.array): input image.
        scale_range (tuple): range values (min, max). Default set to [0, 255].

    Returns:
        numpy.array: output image.
    """
    image_out = np.zeros(image_in.shape)
    cv2.normalize(image_in, image_out, alpha=scale_range[0],
                  beta=scale_range[1], norm_type=cv2.NORM_MINMAX)

    return image_out


# Assignment code
def gradient_x(image):
    """Computes image gradient in X direction.

    Use cv2.Sobel to help you with this function. Additionally you
    should set cv2.Sobel's 'scale' parameter to one eighth and ksize
    to 3.

    Args:
        image (numpy.array): grayscale floating-point image with values in [0.0, 1.0].

    Returns:
        numpy.array: image gradient in the X direction. Output
                     from cv2.Sobel.
    """

    return cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3, scale=1. / 8.)


def gradient_y(image):
    """Computes image gradient in Y direction.

    Use cv2.Sobel to help you with this function. Additionally you
    should set cv2.Sobel's 'scale' parameter to one eighth and ksize
    to 3.

    Args:
        image (numpy.array): grayscale floating-point image with values in [0.0, 1.0].

    Returns:
        numpy.array: image gradient in the Y direction.
                     Output from cv2.Sobel.
    """

    return cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3, scale=1. / 8.)


def optic_flow_lk(img_a, img_b, k_size, k_type, sigma=1):
    """Computes optic flow using the Lucas-Kanade method.

    For efficiency, you should apply a convolution-based method.

    Note: Implement this method using the instructions in the lectures
    and the documentation.

    You are not allowed to use any OpenCV functions that are related
    to Optic Flow.

    Args:
        img_a (numpy.array): grayscale floating-point image with
                             values in [0.0, 1.0].
        img_b (numpy.array): grayscale floating-point image with
                             values in [0.0, 1.0].
        k_size (int): size of averaging kernel to use for weighted
                      averages. Here we assume the kernel window is a
                      square so you will use the same value for both
                      width and height.
        k_type (str): type of kernel to use for weighted averaging,
                      'uniform' or 'gaussian'. By uniform we mean a
                      kernel with the only ones divided by k_size**2.
                      To implement a Gaussian kernel use
                      cv2.getGaussianKernel. The autograder will use
                      'uniform'.
        sigma (float): sigma value if gaussian is chosen. Default
                       value set to 1 because the autograder does not
                       use this parameter.

    Returns:
        tuple: 2-element tuple containing:
            U (numpy.array): raw displacement (in pixels) along
                             X-axis, same size as the input images,
                             floating-point type.
            V (numpy.array): raw displacement (in pixels) along
                             Y-axis, same size and type as U.
    """

    def _window_kernel():
        if k_type == 'gaussian':
            k_1d = cv2.getGaussianKernel(k_size, sigma)
            return k_1d @ k_1d.T
        return np.ones((k_size, k_size), dtype=np.float64) / float(k_size ** 2)

    i_x = gradient_x(img_a)
    i_y = gradient_y(img_a)
    i_t = img_b.astype(np.float64) - img_a.astype(np.float64)

    window = _window_kernel()

    s_xx = cv2.filter2D(i_x * i_x, -1, window)
    s_yy = cv2.filter2D(i_y * i_y, -1, window)
    s_xy = cv2.filter2D(i_x * i_y, -1, window)
    s_xt = cv2.filter2D(i_x * i_t, -1, window)
    s_yt = cv2.filter2D(i_y * i_t, -1, window)

    ridge = max(1e-3 * (s_xx + s_yy).max(), 1e-12)
    s_xx_reg = s_xx + ridge
    s_yy_reg = s_yy + ridge

    determinant = s_xx_reg * s_yy_reg - s_xy * s_xy

    u = (-s_yy_reg * s_xt + s_xy * s_yt) / determinant
    v = (s_xy * s_xt - s_xx_reg * s_yt) / determinant

    return u, v


def reduce_image(image):
    """Reduces an image to half its shape.

    The autograder will pass images with even width and height. It is
    up to you to determine values with odd dimensions. For example the
    output image can be the result of rounding up the division by 2:
    (13, 19) -> (7, 10)

    For simplicity and efficiency, implement a convolution-based
    method using the 5-tap separable filter.

    Follow the process shown in the lecture 6B-L3. Also refer to:
    -  Burt, P. J., and Adelson, E. H. (1983). The Laplacian Pyramid
       as a Compact Image Code
    You can find the link in the problem set instructions.

    Args:
        image (numpy.array): grayscale floating-point image, values in
                             [0.0, 1.0].

    Returns:
        numpy.array: output image with half the shape, same type as the
                     input image.
    """

    binomial_1d = np.array([[1., 4., 6., 4., 1.]]) / 16.
    binomial_2d = binomial_1d.T @ binomial_1d

    smoothed = cv2.filter2D(image, -1, binomial_2d, borderType=cv2.BORDER_REFLECT101)

    return smoothed[::2, ::2]


def gaussian_pyramid(image, levels):
    """Creates a Gaussian pyramid of a given image.

    This method uses reduce_image() at each level. Each image is
    stored in a list of length equal the number of levels.

    The first element in the list ([0]) should contain the input
    image. All other levels contain a reduced version of the previous
    level.

    All images in the pyramid should floating-point with values in 
    [0.0, 1.0].

    Args:
        image (numpy.array): grayscale floating-point image, values
                             in [0.0, 1.0].
        levels (int): number of levels in the resulting pyramid.

    Returns:
        list: Gaussian pyramid, list of numpy.arrays.
    """

    pyramid = [image.astype(np.float64)]
    for _ in range(levels - 1):
        pyramid.append(reduce_image(pyramid[-1]))

    return pyramid


def create_combined_img(img_list):
    """Stacks images from the input pyramid list side-by-side.

    Ordering should be large to small from left to right.

    See the problem set instructions for a reference on how the output
    should look like.

    Make sure you call normalize_and_scale() for each image in the
    pyramid when populating img_out.

    Args:
        img_list (list): list with pyramid images.

    Returns:
        numpy.array: output image with the pyramid images stacked
                     from left to right.
    """

    total_rows = img_list[0].shape[0]
    total_cols = sum(img.shape[1] for img in img_list)

    img_out = np.zeros((total_rows, total_cols), dtype=np.float64)

    col_offset = 0
    for img in img_list:
        scaled = normalize_and_scale(img)
        rows, cols = scaled.shape
        img_out[:rows, col_offset:col_offset + cols] = scaled
        col_offset += cols

    return img_out


def expand_image(image):
    """Expands an image doubling its width and height.

    For simplicity and efficiency, implement a convolution-based
    method using the 5-tap separable filter.

    Follow the process shown in the lecture 6B-L3. Also refer to:
    -  Burt, P. J., and Adelson, E. H. (1983). The Laplacian Pyramid
       as a Compact Image Code

    You can find the link in the problem set instructions.

    Args:
        image (numpy.array): grayscale floating-point image, values
                             in [0.0, 1.0].

    Returns:
        numpy.array: same type as 'image' with the doubled height and
                     width.
    """

    rows, cols = image.shape
    upsampled = np.zeros((rows * 2, cols * 2), dtype=np.float64)
    upsampled[::2, ::2] = image

    binomial_1d = np.array([[1., 4., 6., 4., 1.]]) / 8.
    binomial_2d = binomial_1d.T @ binomial_1d

    return cv2.filter2D(upsampled, -1, binomial_2d, borderType=cv2.BORDER_REFLECT101)


def laplacian_pyramid(g_pyr):
    """Creates a Laplacian pyramid from a given Gaussian pyramid.

    This method uses expand_image() at each level.

    Args:
        g_pyr (list): Gaussian pyramid, returned by gaussian_pyramid().

    Returns:
        list: Laplacian pyramid, with l_pyr[-1] = g_pyr[-1].
    """

    l_pyr = []
    for level in range(len(g_pyr) - 1):
        expanded = expand_image(g_pyr[level + 1])
        rows, cols = g_pyr[level].shape
        l_pyr.append(g_pyr[level] - expanded[:rows, :cols])

    l_pyr.append(g_pyr[-1])

    return l_pyr


def warp(image, U, V, interpolation, border_mode):
    """Warps image using X and Y displacements (U and V).

    This function uses cv2.remap. The autograder will use cubic
    interpolation and the BORDER_REFLECT101 border mode. You may
    change this to work with the problem set images.

    See the cv2.remap documentation to read more about border and
    interpolation methods.

    Args:
        image (numpy.array): grayscale floating-point image, values
                             in [0.0, 1.0].
        U (numpy.array): displacement (in pixels) along X-axis.
        V (numpy.array): displacement (in pixels) along Y-axis.
        interpolation (Inter): interpolation method used in cv2.remap.
        border_mode (BorderType): pixel extrapolation method used in
                                  cv2.remap.

    Returns:
        numpy.array: warped image, such that
                     warped[y, x] = image[y + V[y, x], x + U[y, x]]
    """

    rows, cols = image.shape
    x_coords, y_coords = np.meshgrid(np.arange(cols), np.arange(rows))

    map_x = (x_coords + U).astype(np.float32)
    map_y = (y_coords + V).astype(np.float32)

    return cv2.remap(image, map_x, map_y, interpolation=interpolation,
                      borderMode=border_mode)


def hierarchical_lk(img_a, img_b, levels, k_size, k_type, sigma, interpolation,
                    border_mode):
    """Computes the optic flow using Hierarchical Lucas-Kanade.

    This method should use reduce_image(), expand_image(), warp(),
    and optic_flow_lk().

    Args:
        img_a (numpy.array): grayscale floating-point image, values in
                             [0.0, 1.0].
        img_b (numpy.array): grayscale floating-point image, values in
                             [0.0, 1.0].
        levels (int): Number of levels.
        k_size (int): parameter to be passed to optic_flow_lk.
        k_type (str): parameter to be passed to optic_flow_lk.
        sigma (float): parameter to be passed to optic_flow_lk.
        interpolation (Inter): parameter to be passed to warp.
        border_mode (BorderType): parameter to be passed to warp.

    Returns:
        tuple: 2-element tuple containing:
            U (numpy.array): raw displacement (in pixels) along X-axis,
                             same size as the input images,
                             floating-point type.
            V (numpy.array): raw displacement (in pixels) along Y-axis,
                             same size and type as U.
    """

    def _fit_to(array, shape):
        rows, cols = shape
        fitted = np.zeros(shape, dtype=np.float64)
        r = min(rows, array.shape[0])
        c = min(cols, array.shape[1])
        fitted[:r, :c] = array[:r, :c]
        return fitted

    pyr_a = gaussian_pyramid(img_a, levels)
    pyr_b = gaussian_pyramid(img_b, levels)

    u = np.zeros(pyr_a[-1].shape, dtype=np.float64)
    v = np.zeros(pyr_a[-1].shape, dtype=np.float64)

    for level in range(levels - 1, -1, -1):
        warped_b = warp(pyr_b[level], u, v, interpolation, border_mode)
        du, dv = optic_flow_lk(pyr_a[level], warped_b, k_size, k_type, sigma)
        u = u + du
        v = v + dv

        if level > 0:
            next_shape = pyr_a[level - 1].shape
            u = _fit_to(expand_image(u) * 2.0, next_shape)
            v = _fit_to(expand_image(v) * 2.0, next_shape)

    return u, v

def classify_video(images):
    """Classifies a set of frames as either
        - int(1) == "Running"
        - int(2) == "Walking"
        - int(3) == "Clapping"
    Args:
        images list(numpy.array): greyscale floating-point frames of a video
    Returns:
        int:  Class of video
    """

    k_size = 15
    frame_gap = 2
    max_samples = 20

    n_frames = len(images)
    n_samples = min(max_samples, (n_frames - 1) // frame_gap)
    sample_starts = np.linspace(0, n_frames - 1 - frame_gap,
                                n_samples).astype(int)

    centroids = []
    sampled_indices = []

    for start in sample_starts:
        img_a = images[start]
        img_b = images[start + frame_gap]

        u, v = optic_flow_lk(img_a, img_b, k_size, 'uniform')
        magnitude = np.sqrt(u ** 2 + v ** 2)

        threshold = max(magnitude.mean() * 2.0, 0.1)
        moving = magnitude > threshold
        if moving.sum() < 20:
            continue

        ys, xs = np.nonzero(moving)
        weights = magnitude[moving]
        centroids.append((np.average(xs, weights=weights),
                          np.average(ys, weights=weights)))
        sampled_indices.append(start)

    if len(centroids) < 2:
        return 2

    centroids = np.array(centroids)
    sampled_indices = np.array(sampled_indices)

    step_distance = np.abs(np.diff(centroids[:, 0]))
    step_frames = np.diff(sampled_indices)
    speed = step_distance.sum() / step_frames.sum()

    if speed < 1.0:
        return 3
    elif speed < 2.4:
        return 2
    else:
        return 1
