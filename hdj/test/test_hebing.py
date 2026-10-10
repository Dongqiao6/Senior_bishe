import cv2
import numpy as np

def merge_videos_vertical(video_path1, video_path2, output_path):
    # 打开两个视频
    cap1 = cv2.VideoCapture(video_path1)
    cap2 = cv2.VideoCapture(video_path2)

    # 获取视频属性
    fps1 = cap1.get(cv2.CAP_PROP_FPS)
    fps2 = cap2.get(cv2.CAP_PROP_FPS)
    width1 = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    height1 = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width2 = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
    height2 = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 确定统一的帧率（取两者较大值或较小值？这里取两者平均或第一个？简单取第一个）
    fps = fps1  # 或者 max(fps1, fps2) 或者平均，这里用第一个

    # 确定统一的宽度：取两者最大宽度，并将每个视频缩放至该宽度（保持宽高比）
    target_width = max(width1, width2)
    # 计算缩放后的高度
    new_height1 = int(height1 * target_width / width1)
    new_height2 = int(height2 * target_width / width2)

    # 定义视频编码器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 或者 'avc1'
    out = cv2.VideoWriter(output_path, fourcc, fps, (target_width, new_height1 + new_height2))

    while True:
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        # 如果任一视频结束，则停止（可调整策略）
        if not ret1 or not ret2:
            break

        # 缩放帧至目标宽度
        if width1 != target_width:
            frame1 = cv2.resize(frame1, (target_width, new_height1))
        if width2 != target_width:
            frame2 = cv2.resize(frame2, (target_width, new_height2))

        # 垂直拼接
        merged = np.vstack((frame1, frame2))

        # 写入
        out.write(merged)

    # 释放
    cap1.release()
    cap2.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    video_path1 = r"/home/yanglab/下载/hdj/recordings/435_color_13.mp4"
    video_path2 = r"/home/yanglab/下载/hdj/recordings/usb_color_13.mp4"
    output_path = r"/home/yanglab/下载/hdj/recordings/merged_output_13.mp4"
    merge_videos_vertical(video_path1, video_path2, output_path)