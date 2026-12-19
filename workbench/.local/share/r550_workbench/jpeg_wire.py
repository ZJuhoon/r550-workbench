"""Wire format: ROS capture timestamp, bounded UTF-8 frame id, JPEG bytes."""
import struct
HEADER = struct.Struct('!qHI')
MAX_JPEG = 512 * 1024
TOPIC = '/r550/vision/compressed'