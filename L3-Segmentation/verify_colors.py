# Cityscapes class names (34 classes total)
class_names = [
    'unlabeled', 'ego vehicle', 'rectification border', 'out of roi', 'static',
    'dynamic', 'ground', 'road', 'sidewalk', 'parking', 'rail track', 'building',
    'wall', 'fence', 'guard rail', 'bridge', 'tunnel', 'pole', 'polegroup',
    'traffic light', 'traffic sign', 'vegetation', 'terrain', 'sky', 'person',
    'rider', 'car', 'truck', 'bus', 'caravan', 'trailer', 'train', 'motorcycle', 'bicycle'
]

COLOR_PALETTE = [
    [0, 0, 0],        # 0: unlabeled
    [0, 0, 0],        # 1: ego vehicle
    [0, 0, 0],        # 2: rectification border
    [0, 0, 0],        # 3: out of roi
    [0, 0, 0],        # 4: static
    [111, 74, 0],     # 5: dynamic
    [81, 0, 81],      # 6: ground
    [128, 64, 128],   # 7: road
    [244, 35, 232],   # 8: sidewalk
    [250, 170, 160],  # 9: parking
    [230, 150, 140],  # 10: rail track
    [70, 70, 70],     # 11: building
    [102, 102, 156],  # 12: wall
    [190, 153, 153],  # 13: fence
    [180, 165, 180],  # 14: guard rail
    [150, 100, 100],  # 15: bridge
    [150, 120, 90],   # 16: tunnel
    [153, 153, 153],  # 17: pole
    [153, 153, 153],  # 18: polegroup
    [250, 170, 30],   # 19: traffic light
    [220, 220, 0],    # 20: traffic sign
    [107, 142, 35],   # 21: vegetation
    [152, 251, 152],  # 22: terrain
    [70, 130, 180],   # 23: sky
    [220, 20, 60],    # 24: person
    [255, 0, 0],      # 25: rider
    [0, 0, 142],      # 26: car
    [0, 0, 70],       # 27: truck
    [0, 60, 100],     # 28: bus
    [0, 0, 90],       # 29: caravan
    [0, 0, 110],      # 30: trailer
    [0, 80, 100],     # 31: train
    [0, 0, 230],      # 32: motorcycle
    [119, 11, 32]     # 33: bicycle
]

print("✓ Cityscapes Class to Color Mapping")
print("=" * 60)
print(f"Total classes: {len(class_names)}")
print(f"Total colors: {len(COLOR_PALETTE)}")
print("\nImportant classes:")
for i in [7, 8, 11, 21, 23, 24, 26, 27, 28, 32, 33]:
    print(f"{i:2d}. {class_names[i]:20s} -> RGB{COLOR_PALETTE[i]}")
