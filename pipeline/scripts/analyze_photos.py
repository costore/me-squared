"""Offline photo inventory, face localization, suitability and observed coverage."""
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from scipy.spatial.transform import Rotation
from .common import ROOT, REPORT, MODELS, CONFIG, CP, write, read, digest

register_heif_opener()
ASSETS = ROOT/'assets'
FORMATS = {'.jpg', '.jpeg', '.jfif', '.png', '.heic', '.heif', '.webp', '.tif', '.tiff',
           '.avif', '.bmp'}
PHOTO = CP / 'photos'
PHOTO.mkdir(exist_ok=True)
OPTIONS = CONFIG['analysis']
POSES = dict(front=(-19, 19), oblique_positive=(19, 64), oblique_negative=(-64, -19),
             profile_positive=(64, 121), profile_negative=(-120, -64))
# MediaPipe contour order
OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,
        148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]


def discover(folder=ASSETS):
    return sorted(p for p in Path(folder).rglob('*') if p.is_file() and
                  p.suffix.lower() in FORMATS and not p.is_symlink())


def decode(path):
    with Image.open(path) as image:
        exif = image.getexif()
        info = {}
        if 34665 in exif:
            data = exif.get_ifd(34665)
            for k, key in [(37386, 'focal_mm'), (41989, 'equiv35_mm')]:
                if data.get(k):
                    info[key] = float(data[k])
        return np.array(ImageOps.exif_transpose(image).convert('RGB')), info


def choose(rows):
    choices = {}
    for name, (low, high) in POSES.items():
        eligible = [r for r in rows if 'error' not in r and low <= r['yaw_deg'] < high]
        winner = max(eligible, key=lambda r: r['geometry_score']*.65+r['texture_score']*.35,
                     default={})
        choices[name] = winner.get('file')
    return choices


def detector():
    import mediapipe as mp
    vision = mp.tasks.vision
    return vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS/'face_landmarker.task')),
            num_faces=OPTIONS['max_faces'], min_face_detection_confidence=OPTIONS['min_confidence'],
            min_face_presence_confidence=OPTIONS['min_confidence'],
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))


def segmenter():
    import mediapipe as mp
    v = mp.tasks.vision
    return v.ImageSegmenter.create_from_options(v.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS/'multiclass.tflite')),
        output_category_mask=True, output_confidence_masks=False))


def mp_image(img):
    import mediapipe as mp
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))


def landmarks(img, model):
    h, w = img.shape[:2]
    result = model.detect(mp_image(img))
    if not result.face_landmarks:
        raise ValueError("未找到人脸")
    faces = [np.array([[p.x*w, p.y*h, p.z*w] for p in pts])
             for pts in result.face_landmarks]
    i = int(np.argmax([np.prod(np.ptp(f[:, :2], axis=0)) for f in faces]))
    blend = {s.category_name: float(s.score) for s in result.face_blendshapes[i]}
    angles = Rotation.from_matrix(result.facial_transformation_matrixes[i][:3,:3]).as_euler(
        'xyz', degrees=True)
    return faces[i], angles, blend, len(faces)


def quality(rgb, pts, pose, blend, seg):
    mono = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    w = np.ptp(pts[:,0])
    oval = np.zeros(mono.shape, np.uint8)
    cv.fillPoly(oval, [np.rint(pts[OVAL, :2]).astype('int32')], 1)
    region = cv.erode(oval, np.ones((int(max(w*.03,1)),)*2, np.uint8)) == 1
    if not region.any() or w < OPTIONS['min_face_width']:
        raise ValueError("可用脸部像素不足")
    y = mono[region]
    p05, med, p95 = np.percentile(y, [5, 50, 95])
    light = float((y<8).mean()+(y>247).mean())
    blur = float(cv.Laplacian(mono, cv.CV_32F)[region].var())
    occluded = float(np.mean(seg[region] != 3))
    accessory = float(np.mean(seg[region] == 5))
    sharp = np.clip(np.log1p(blur)/np.log(180), 0, 1)
    neutral = np.exp(-sum(blend[k]**2 for k in ['jawOpen','mouthSmileLeft',
                     'mouthSmileRight','mouthPucker','browDownLeft','browDownRight']))
    common = np.clip(w / 650., 0, 1)**.5*(1-occluded)*np.exp(-abs(pose[0])/80)
    return dict(face_width_px=float(w), percentiles_5_50_95=[p05, med, p95],
                clipping_fraction=light, laplacian_var=blur,
                possible_occlusion_fraction=occluded, accessory_fraction=accessory,
                expression_neutral_estimate=float(neutral),
                eyelid_open_px=[np.linalg.norm(pts[a,:2]-pts[b,:2])
                                 for a,b in ((159,145),(386,374))],
                mouth_gap_px=float(np.linalg.norm(pts[13,:2]-pts[14,:2])),
                geometry_score=float(common*(.5+.5*neutral)*(.6+.4*sharp)),
                texture_score=float(common*(1-light)*sharp))


def annotate(rgb, pts, seg, name):
    overlay = rgb.copy()
    overlay[seg == 5] = (overlay[seg == 5]*.33 + np.array([236,60,117])*.67).astype('uint8')
    for i, (x,y,_) in enumerate(pts):
        cv.circle(overlay, (round(x),round(y)), 2 if i<468 else 4,
                  (69,245,201) if i<468 else (255,204,74), -1, cv.LINE_AA)
    Image.fromarray(overlay).save(REPORT / f'landmarks_{name}.png')


def inspect(file, face, segment):
    rgb, exif = decode(file)
    h,w = rgb.shape[:2]
    sha = digest(file)
    name = sha[:16]
    ann = ROOT / 'configs/annotations' / (name + '.json')
    notes = read(ann) if ann.is_file() else {}
    info = dict(file=file.relative_to(ROOT).as_posix(), width=w, height=h, exif=exif,
                id=name, sha256=sha, notes=notes.get('observations', []),
                distortion="缺少标定板或已知内参，径向畸变无法单独确定。使用针孔模型并报告焦距假设。")
    try:
        pts, angles, blend, count = landmarks(rgb,face)
        seg = segment.segment(mp_image(rgb)).category_mask.numpy_view().copy()
        info.update(face_count=count, yaw_deg=angles[1], pitch_deg=angles[0], roll_deg=angles[2],
                    blendshapes=blend, **quality(rgb,pts,angles,blend,seg))
        if count > 1:
            raise ValueError("检测到多人，自动拟合排除此文件")
    except ValueError as error:
        info['error'] = str(error)
        return info
    annotate(rgb,pts,seg,name)
    np.savez_compressed(PHOTO / (name+'.npz'), pts=pts, seg=seg)
    return info


def get_data(row):
    payload = np.load(PHOTO/(row['id']+'.npz'))
    ann = ROOT / 'configs/annotations' / (row['id']+'.json')
    return dict(row=row, pts=payload['pts'], seg=payload['seg'],
                rgb=decode(ROOT/row['file'])[0], ann=read(ann) if ann.is_file() else {})


def selected():
    data = read(REPORT/'photos.json')
    by_name = {r['file']:r for r in data['photos']}
    return [get_data(by_name[file]) for file in data['selected']]


def markdown(rows, views, selected_files):
    lines = ["# 照片分析", "", "全程本地处理。方向按检测器的旋转符号分组。适用度是筛选启发值，不能用来衡量身份还原度。", "",
             "| 文件 | 尺寸 | 人脸数 | 偏航 / 俯仰 / 翻滚 ° | 脸宽 px | 清晰度 | 亮度 P5 / P50 / P95 | 疑似遮挡 | 几何 / 纹理 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if 'error' in r:
            lines.append(f"| {r['file']} | {r.get('width','?')}×{r.get('height','?')} | {r['error']} | | | | | | |")
            continue
        light = ' / '.join(str(round(x)) for x in r['percentiles_5_50_95'])
        lines.append(f"| {r['file']} | {r['width']}×{r['height']} | {r['face_count']} | "
                     f"{r['yaw_deg']:.1f} / {r['pitch_deg']:.1f} / {r['roll_deg']:.1f} | "
                     f"{r['face_width_px']:.0f} | {r['laplacian_var']:.1f} | {light} | "
                     f"{r['possible_occlusion_fraction']:.1%} | {r['geometry_score']:.2f} / {r['texture_score']:.2f} |")
    lines += ['', '清晰度采用脸内灰度拉普拉斯方差，遮挡按面部椭圆内分割结果估算。镜片折射、强反光和阴影可能漏检。']
    for r in rows:
        if 'error' in r:
            continue
        lines += ['',f"## {r['file']}", '', f"眼睑间距（图左、图右）{np.round(r['eyelid_open_px'],1).tolist()} px，唇间隙 {r['mouth_gap_px']:.1f} px。{r['distortion']}",
                  '', *r['notes'], '', f"[查看关键点和附件分割](landmarks_{r['id']}.png)"]
    lines += ['', '## 视角覆盖', '']
    labels = ('正面','正向斜侧','负向斜侧','正向侧面','负向侧面')
    lines.extend(f"- {label}　{name or '无'}" for label,name in zip(labels, views.values()))
    if len(selected_files) == 1:
        lines += ['', '**仅有单视角证据。** 不可从中验证真实毫米尺度、侧面深度、头顶、后脑、耳后和口腔。推断形状来自统计先验。该照片同时用于拟合与对照，无独立测试视角。']
    lines += ['', 'JPEG 的有效脸宽与 UV 图的输出尺寸不同。皮肤微结构和未见区域需要合成补足。']
    (REPORT/'photo_analysis.md').write_text('\n'.join(lines)+'\n')


def main():
    rows=[]
    with detector() as face, segmenter() as seg:
        for path in discover():
            try:
                rows.append(inspect(path, face, seg))
            except (OSError, ValueError) as error:
                rows.append(dict(file=path.relative_to(ROOT).as_posix(), error=str(error)))
    views=choose(rows)
    files=list(dict.fromkeys(v for v in views.values() if v))
    valid = [r for r in rows if 'error' not in r]
    for r in sorted(valid,key=lambda r:-r['geometry_score']):
        if r['file'] not in files and r['sha256'] not in {t['sha256'] for t in valid if t['file'] in files}:
            files.append(r['file'])
    files=files[:OPTIONS['max_views']]
    write(REPORT/'photos.json',dict(photos=rows,views=views,selected=files))
    markdown(rows, views, files)
    if not files:
        raise RuntimeError("No usable views. See reports/photo_analysis.md")
    print('Input views', files)


if __name__=='__main__':
    main()
