"""GTSRB class names (official ids 0-42): (Chinese name, English name)."""

IMAGE_SIZE = 32
IMAGE_CHANNELS = 3

CLASSES = [
    ("限速 20 km/h", "Speed limit 20 km/h"),
    ("限速 30 km/h", "Speed limit 30 km/h"),
    ("限速 50 km/h", "Speed limit 50 km/h"),
    ("限速 60 km/h", "Speed limit 60 km/h"),
    ("限速 70 km/h", "Speed limit 70 km/h"),
    ("限速 80 km/h", "Speed limit 80 km/h"),
    ("解除限速 80 km/h", "End of speed limit 80"),
    ("限速 100 km/h", "Speed limit 100 km/h"),
    ("限速 120 km/h", "Speed limit 120 km/h"),
    ("禁止超车", "No passing"),
    ("3.5 吨以上车辆禁止超车", "No passing for vehicles over 3.5 tons"),
    ("下一路口优先通行", "Right-of-way at next intersection"),
    ("优先道路", "Priority road"),
    ("让行", "Yield"),
    ("停车", "Stop"),
    ("禁止车辆通行", "No vehicles"),
    ("禁止 3.5 吨以上车辆通行", "Vehicles over 3.5 tons prohibited"),
    ("禁止驶入", "No entry"),
    ("注意危险", "General caution"),
    ("向左急弯", "Dangerous curve left"),
    ("向右急弯", "Dangerous curve right"),
    ("连续弯路", "Double curve"),
    ("路面颠簸", "Bumpy road"),
    ("路面湿滑", "Slippery road"),
    ("右侧变窄", "Road narrows on the right"),
    ("道路施工", "Road work"),
    ("交通信号灯", "Traffic signals"),
    ("行人", "Pedestrians"),
    ("注意儿童", "Children crossing"),
    ("注意自行车", "Bicycles crossing"),
    ("注意冰雪", "Beware of ice/snow"),
    ("注意野生动物", "Wild animals crossing"),
    ("解除所有限速和禁止超车", "End of all speed and passing limits"),
    ("前方右转", "Turn right ahead"),
    ("前方左转", "Turn left ahead"),
    ("只准直行", "Ahead only"),
    ("直行或右转", "Go straight or right"),
    ("直行或左转", "Go straight or left"),
    ("靠右行驶", "Keep right"),
    ("靠左行驶", "Keep left"),
    ("环岛行驶", "Roundabout mandatory"),
    ("解除禁止超车", "End of no passing"),
    ("解除 3.5 吨以上车辆禁止超车", "End of no passing by vehicles over 3.5 tons"),
]

NUM_CLASSES = len(CLASSES)
assert NUM_CLASSES == 43
