"""Problem Set 4: Motion Detection"""

import os

import cv2
import numpy as np

import ps4

# I/O directories
input_dir = "input_images"
output_dir = "./"

# Utility code
def quiver(u, v, scale, stride, color=(0, 255, 0)):

    img_out = np.zeros((v.shape[0], u.shape[1], 3), dtype=np.uint8)

    for y in range(0, v.shape[0], stride):

        for x in range(0, u.shape[1], stride):

            cv2.line(img_out, (x, y),
                     (x + int(u[y, x] * scale), y + int(v[y, x] * scale)),
                     color, 1)
            cv2.circle(img_out,
                       (x + int(u[y, x] * scale), y + int(v[y, x] * scale)), 1,
                       color, 1)
    return img_out


# Functions you need to complete:


def scale_u_and_v(u, v, level, pyr):
    """Scales up U and V arrays to match the image dimensions assigned 
    to the first pyramid level: pyr[0].

    You will use this method in part 3. In this section you are asked 
    to select a level in the gaussian pyramid which contains images 
    that are smaller than the one located in pyr[0]. This function 
    should take the U and V arrays computed from this lower level and 
    expand them to match a the size of pyr[0].

    This function consists of a sequence of ps4.expand_image operations 
    based on the pyramid level used to obtain both U and V. Multiply 
    the result of expand_image by 2 to scale the vector values. After 
    each expand_image operation you should adjust the resulting arrays 
    to match the current level shape 
    i.e. U.shape == pyr[current_level].shape and 
    V.shape == pyr[current_level].shape. In case they don't, adjust
    the U and V arrays by removing the extra rows and columns.

    Hint: create a for loop from level-1 to 0 inclusive.

    Both resulting arrays' shapes should match pyr[0].shape.

    Args:
        u: U array obtained from ps4.optic_flow_lk
        v: V array obtained from ps4.optic_flow_lk
        level: level value used in the gaussian pyramid to obtain U 
               and V (see part_3)
        pyr: gaussian pyramid used to verify the shapes of U and V at 
             each iteration until the level 0 has been met.

    Returns:
        tuple: two-element tuple containing:
            u (numpy.array): scaled U array of shape equal to 
                             pyr[0].shape
            v (numpy.array): scaled V array of shape equal to 
                             pyr[0].shape
    """

    for lvl in range(level - 1, -1, -1):
        u = ps4.expand_image(u) * 2.0
        v = ps4.expand_image(v) * 2.0

        target_shape = pyr[lvl].shape
        u = u[:target_shape[0], :target_shape[1]]
        v = v[:target_shape[0], :target_shape[1]]

    return u, v


def interpolate_frame(img_a, img_b, u, v, t, interpolation, border_mode):
    """Synthesizes the in-between frame I_t, t in (0, 1), from img_a (I_0)
    and img_b (I_1) given the flow (u, v) from img_a to img_b.

    Backward-warps each endpoint toward time t and blends:
        I_t(x) = (1 - t) * I_0(x - t*u(x)) + t * I_1(x + (1 - t)*u(x))
    which follows from the assignment's splatting formula
        I_t(x0 + t*u0) = (1 - t) * I_0(x0) + t * I_1(x0 + u0)
    by substituting x = x0 + t*u0.
    """
    warped_a = ps4.warp(img_a, -t * u, -t * v, interpolation, border_mode)
    warped_b = ps4.warp(img_b, (1 - t) * u, (1 - t) * v, interpolation,
                        border_mode)

    return (1 - t) * warped_a + t * warped_b


def make_frame_grid(frames):
    """Lays out 6 grayscale [0.0, 1.0] frames in a 2x3 grid (I_0..I_1 in
    reading order) and returns a uint8 image ready for cv2.imwrite.
    """
    frames = [np.clip(frame, 0.0, 1.0) for frame in frames]
    top_row = np.hstack(frames[:3])
    bottom_row = np.hstack(frames[3:])

    return (np.vstack([top_row, bottom_row]) * 255).astype(np.uint8)


def part_1a():

    shift_0 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'Shift0.png'),
                         0) / 255.
    shift_r2 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'ShiftR2.png'),
                          0) / 255.
    shift_r5_u5 = cv2.imread(
        os.path.join(input_dir, 'TestSeq', 'ShiftR5U5.png'), 0) / 255.

    # Optional: smooth the images if LK doesn't work well on raw images
    k_size = 15  # TODO: Select a kernel size
    k_type = "uniform"  # TODO: Select a kernel type
    sigma = 1  # TODO: Select a sigma value if you are using a gaussian kernel
    u, v = ps4.optic_flow_lk(shift_0, shift_r2, k_size, k_type, sigma)

    # Flow image
    u_v = quiver(u, v, scale=3, stride=10)
    cv2.imwrite(os.path.join(output_dir, "ps4-1-a-1.png"), u_v)

    blur_k = 25
    shift_0_smooth = cv2.GaussianBlur(shift_0, (blur_k, blur_k), 0)
    shift_r5_u5_smooth = cv2.GaussianBlur(shift_r5_u5, (blur_k, blur_k), 0)

    k_size = 35  # TODO: Select a kernel size
    k_type = "uniform"  # TODO: Select a kernel type
    sigma = 1  # TODO: Select a sigma value if you are using a gaussian kernel
    u, v = ps4.optic_flow_lk(shift_0_smooth, shift_r5_u5_smooth, k_size,
                             k_type, sigma)

    # Flow image
    u_v = quiver(u, v, scale=3, stride=10)
    cv2.imwrite(os.path.join(output_dir, "ps4-1-a-2.png"), u_v)


def part_1b():
    """Performs the same operations applied in part_1a using the images
    ShiftR10, ShiftR20 and ShiftR40.

    You will compare the base image Shift0.png with the remaining
    images located in the directory TestSeq:
    - ShiftR10.png
    - ShiftR20.png
    - ShiftR40.png

    Make sure you explore different parameters and/or pre-process the
    input images to improve your results.

    In this part you should save the following images:
    - ps4-1-b-1.png
    - ps4-1-b-2.png
    - ps4-1-b-3.png

    Returns:
        None
    """
    shift_0 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'Shift0.png'),
                         0) / 255.
    shift_r10 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'ShiftR10.png'),
                           0) / 255.
    shift_r20 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'ShiftR20.png'),
                           0) / 255.
    shift_r40 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'ShiftR40.png'),
                           0) / 255.

    targets = [
        (shift_r10, "ps4-1-b-1.png"),
        (shift_r20, "ps4-1-b-2.png"),
        (shift_r40, "ps4-1-b-3.png"),
    ]

    blur_k = 21
    k_size = 31
    k_type = "uniform"
    sigma = 1

    base_smooth = cv2.GaussianBlur(shift_0, (blur_k, blur_k), 0)

    for shift_img, out_name in targets:
        shift_smooth = cv2.GaussianBlur(shift_img, (blur_k, blur_k), 0)

        u, v = ps4.optic_flow_lk(base_smooth, shift_smooth, k_size, k_type,
                                 sigma)

        u_v = quiver(u, v, scale=3, stride=10)
        cv2.imwrite(os.path.join(output_dir, out_name), u_v)


def part_2():

    yos_img_01 = cv2.imread(
        os.path.join(input_dir, 'DataSeq1', 'yos_img_01.jpg'), 0) / 255.

    # 2a
    levels = 4
    yos_img_01_g_pyr = ps4.gaussian_pyramid(yos_img_01, levels)
    yos_img_01_g_pyr_img = ps4.create_combined_img(yos_img_01_g_pyr)
    cv2.imwrite(os.path.join(output_dir, "ps4-2-a-1.png"),
                yos_img_01_g_pyr_img)

    # 2b
    yos_img_01_l_pyr = ps4.laplacian_pyramid(yos_img_01_g_pyr)

    yos_img_01_l_pyr_img = ps4.create_combined_img(yos_img_01_l_pyr)
    cv2.imwrite(os.path.join(output_dir, "ps4-2-b-1.png"),
                yos_img_01_l_pyr_img)


def part_3a_1():
    yos_img_01 = cv2.imread(
        os.path.join(input_dir, 'DataSeq1', 'yos_img_01.jpg'), 0) / 255.
    yos_img_02 = cv2.imread(
        os.path.join(input_dir, 'DataSeq1', 'yos_img_02.jpg'), 0) / 255.

    levels = 3  # Define the number of pyramid levels
    yos_img_01_g_pyr = ps4.gaussian_pyramid(yos_img_01, levels)
    yos_img_02_g_pyr = ps4.gaussian_pyramid(yos_img_02, levels)

    level_id = 1  # TODO: Select the level number (or id) you wish to use
    k_size = 31  # TODO: Select a kernel size
    k_type = "uniform"  # TODO: Select a kernel type
    sigma = 1  # TODO: Select a sigma value if you are using a gaussian kernel
    u, v = ps4.optic_flow_lk(yos_img_01_g_pyr[level_id],
                             yos_img_02_g_pyr[level_id], k_size, k_type, sigma)

    u, v = scale_u_and_v(u, v, level_id, yos_img_02_g_pyr)

    interpolation = cv2.INTER_CUBIC  # You may try different values
    border_mode = cv2.BORDER_REFLECT101  # You may try different values
    yos_img_02_warped = ps4.warp(yos_img_02, u, v, interpolation, border_mode)

    diff_yos_img_01_02 = yos_img_01 - yos_img_02_warped
    cv2.imwrite(os.path.join(output_dir, "ps4-3-a-1.png"),
                ps4.normalize_and_scale(diff_yos_img_01_02))


def part_3a_2():
    yos_img_02 = cv2.imread(
        os.path.join(input_dir, 'DataSeq1', 'yos_img_02.jpg'), 0) / 255.
    yos_img_03 = cv2.imread(
        os.path.join(input_dir, 'DataSeq1', 'yos_img_03.jpg'), 0) / 255.

    levels = 3  # Define the number of pyramid levels
    yos_img_02_g_pyr = ps4.gaussian_pyramid(yos_img_02, levels)
    yos_img_03_g_pyr = ps4.gaussian_pyramid(yos_img_03, levels)

    level_id = 1  # TODO: Select the level number (or id) you wish to use
    k_size = 31  # TODO: Select a kernel size
    k_type = "uniform"  # TODO: Select a kernel type
    sigma = 1  # TODO: Select a sigma value if you are using a gaussian kernel
    u, v = ps4.optic_flow_lk(yos_img_02_g_pyr[level_id],
                             yos_img_03_g_pyr[level_id], k_size, k_type, sigma)

    u, v = scale_u_and_v(u, v, level_id, yos_img_03_g_pyr)

    interpolation = cv2.INTER_CUBIC  # You may try different values
    border_mode = cv2.BORDER_REFLECT101  # You may try different values
    yos_img_03_warped = ps4.warp(yos_img_03, u, v, interpolation, border_mode)

    diff_yos_img = yos_img_02 - yos_img_03_warped
    cv2.imwrite(os.path.join(output_dir, "ps4-3-a-2.png"),
                ps4.normalize_and_scale(diff_yos_img))


def part_4a():
    shift_0 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'Shift0.png'),
                         0) / 255.
    shift_r10 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'ShiftR10.png'),
                           0) / 255.
    shift_r20 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'ShiftR20.png'),
                           0) / 255.
    shift_r40 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'ShiftR40.png'),
                           0) / 255.

    levels = 5  # TODO: Define the number of levels
    k_size = 9  # TODO: Select a kernel size
    k_type = "uniform"  # TODO: Select a kernel type
    sigma = 1  # TODO: Select a sigma value if you are using a gaussian kernel
    interpolation = cv2.INTER_CUBIC  # You may try different values
    border_mode = cv2.BORDER_REFLECT101  # You may try different values

    u10, v10 = ps4.hierarchical_lk(shift_0, shift_r10, levels, k_size, k_type,
                                   sigma, interpolation, border_mode)

    u_v = quiver(u10, v10, scale=3, stride=10)
    cv2.imwrite(os.path.join(output_dir, "ps4-4-a-1.png"), u_v)

    # You may want to try different parameters for the remaining function
    # calls.
    u20, v20 = ps4.hierarchical_lk(shift_0, shift_r20, levels, k_size, k_type,
                                   sigma, interpolation, border_mode)

    u_v = quiver(u20, v20, scale=3, stride=10)
    cv2.imwrite(os.path.join(output_dir, "ps4-4-a-2.png"), u_v)

    u40, v40 = ps4.hierarchical_lk(shift_0, shift_r40, levels, k_size, k_type,
                                   sigma, interpolation, border_mode)
    u_v = quiver(u40, v40, scale=3, stride=10)
    cv2.imwrite(os.path.join(output_dir, "ps4-4-a-3.png"), u_v)


def part_4b():
    urban_img_01 = cv2.imread(os.path.join(input_dir, 'Urban2', 'urban01.png'),
                              0) / 255.
    urban_img_02 = cv2.imread(os.path.join(input_dir, 'Urban2', 'urban02.png'),
                              0) / 255.

    levels = 6  # TODO: Define the number of levels
    k_size = 9  # TODO: Select a kernel size
    k_type = "uniform"  # TODO: Select a kernel type
    sigma = 1  # TODO: Select a sigma value if you are using a gaussian kernel
    interpolation = cv2.INTER_CUBIC  # You may try different values
    border_mode = cv2.BORDER_REFLECT101  # You may try different values

    u, v = ps4.hierarchical_lk(urban_img_01, urban_img_02, levels, k_size,
                               k_type, sigma, interpolation, border_mode)

    u_v = quiver(u, v, scale=3, stride=10)
    cv2.imwrite(os.path.join(output_dir, "ps4-4-b-1.png"), u_v)

    interpolation = cv2.INTER_CUBIC  # You may try different values
    border_mode = cv2.BORDER_REFLECT101  # You may try different values
    urban_img_02_warped = ps4.warp(urban_img_02, u, v, interpolation,
                                   border_mode)

    diff_img = urban_img_01 - urban_img_02_warped
    cv2.imwrite(os.path.join(output_dir, "ps4-4-b-2.png"),
                ps4.normalize_and_scale(diff_img))


def part_5a():
    """Frame interpolation

    Follow the instructions in the problem set instructions.

    Place all your work in this file and this section.
    """
    shift_0 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'Shift0.png'),
                         0) / 255.
    shift_r10 = cv2.imread(os.path.join(input_dir, 'TestSeq', 'ShiftR10.png'),
                           0) / 255.

    levels = 5
    k_size = 9
    k_type = "uniform"
    sigma = 1
    interpolation = cv2.INTER_CUBIC
    border_mode = cv2.BORDER_REFLECT101

    u, v = ps4.hierarchical_lk(shift_0, shift_r10, levels, k_size, k_type,
                               sigma, interpolation, border_mode)

    frames = [shift_0]
    for t in (0.2, 0.4, 0.6, 0.8):
        frames.append(interpolate_frame(shift_0, shift_r10, u, v, t,
                                        interpolation, border_mode))
    frames.append(shift_r10)

    cv2.imwrite(os.path.join(output_dir, "ps4-5-a-1.png"),
                make_frame_grid(frames))


def part_5b():
    """Frame interpolation

    Follow the instructions in the problem set instructions.

    Place all your work in this file and this section.
    """
    mc01 = cv2.imread(os.path.join(input_dir, 'MiniCooper', 'mc01.png'),
                      0) / 255.
    mc02 = cv2.imread(os.path.join(input_dir, 'MiniCooper', 'mc02.png'),
                      0) / 255.
    mc03 = cv2.imread(os.path.join(input_dir, 'MiniCooper', 'mc03.png'),
                      0) / 255.

    levels = 4
    k_size = 15
    k_type = "uniform"
    sigma = 1
    interpolation = cv2.INTER_CUBIC
    border_mode = cv2.BORDER_REFLECT101

    pairs = [(mc01, mc02, "ps4-5-b-1.png"), (mc02, mc03, "ps4-5-b-2.png")]

    for img_a, img_b, out_name in pairs:
        u, v = ps4.hierarchical_lk(img_a, img_b, levels, k_size, k_type,
                                   sigma, interpolation, border_mode)

        frames = [img_a]
        for t in (0.2, 0.4, 0.6, 0.8):
            frames.append(interpolate_frame(img_a, img_b, u, v, t,
                                            interpolation, border_mode))
        frames.append(img_b)

        cv2.imwrite(os.path.join(output_dir, out_name),
                    make_frame_grid(frames))


def estimate_motion_speed(images, k_size=15, frame_gap=2, max_samples=20):
    """Reporting-only helper: mirrors ps4.classify_video's internal motion
    speed statistic so part_6() can print a confidence figure alongside
    each predicted class, without changing classify_video's int-only
    return type required by the assignment API.
    """
    n_frames = len(images)
    n_samples = min(max_samples, (n_frames - 1) // frame_gap)
    sample_starts = np.linspace(0, n_frames - 1 - frame_gap,
                                n_samples).astype(int)

    centroids = []
    sampled_indices = []
    for start in sample_starts:
        u, v = ps4.optic_flow_lk(images[start], images[start + frame_gap],
                                 k_size, 'uniform')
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
        return 0.0

    centroids = np.array(centroids)
    sampled_indices = np.array(sampled_indices)
    step_distance = np.abs(np.diff(centroids[:, 0]))
    step_frames = np.diff(sampled_indices)

    return step_distance.sum() / step_frames.sum()


def part_6():
    """Challenge Problem

    Follow the instructions in the problem set instructions.

    Place all your work in this file and this section.
    """
    video_dir = os.path.join(input_dir, 'videos')
    class_names = {1: "Running", 2: "Walking", 3: "Clapping"}

    videos = [
        ("person01_running_d2_uncomp.avi", "Running"),
        ("person08_running_d4_uncomp.avi", "Running"),
        ("person04_walking_d4_uncomp.avi", "Walking"),
        ("person06_walking_d1_uncomp.avi", "Walking"),
        ("person14_handclapping_d3_uncomp.avi", "Clapping"),
        ("person10_handclapping_d4_uncomp.avi", "Clapping"),
    ]

    lines = []
    correct = 0
    for fname, true_label in videos:
        frames = ps4.read_video(os.path.join(video_dir, fname))
        gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) / 255.
                      for f in frames]

        predicted = ps4.classify_video(gray_frames)
        speed = estimate_motion_speed(gray_frames)

        predicted_label = class_names[predicted]
        is_correct = predicted_label == true_label
        correct += int(is_correct)

        line = (f"{fname}: predicted={predicted} ({predicted_label}), "
               f"true={true_label}, motion_speed={speed:.2f} px/frame, "
               f"{'correct' if is_correct else 'WRONG'}")
        print(line)
        lines.append(line)

    summary = f"\n{correct}/{len(videos)} correct"
    print(summary)
    lines.append(summary)

    with open(os.path.join(output_dir, "ps4-6-report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == '__main__':
    part_1a()
    part_1b()
    part_2()
    part_3a_1()
    part_3a_2()
    part_4a()
    part_4b()
    part_5a()
    part_5b()
    part_6()
