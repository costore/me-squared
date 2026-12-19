"""Only downloads public tools and model data by fixed URL. No image inputs."""
import subprocess
import zipfile
import shutil
import os
from pathlib import Path
from .common import ROOT, CACHE, MODELS, digest

ICT = 'da5f95a607f5e6b37755b38d3385d7f2853732e5'
B = 'blender-4.5.18-linux-x64'
TOOLS = ROOT / '.tools'
DEPTH = 'https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/5426e4f0f36572d16453bbda7a8389317b1bef99/'
DEPTH_FILES = {
    'config.json': 'c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75',
    'preprocessor_config.json': 'd41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84',
    'model.safetensors': '3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70',
}

def prepare_depth():
    directory=MODELS/'dav2'
    directory.mkdir(exist_ok=True)
    for name,sha in DEPTH_FILES.items():
        fetch(directory/name,sha,DEPTH+name)

WEIGHTS = {
    'face_landmarker.task': (
        '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff',
        'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'),
    'multiclass.tflite': (
        'c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0',
        'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite'),
    'face_recognition_sface_2021dec.onnx': (
        '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79',
        'https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx',
        'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx')
}


def valid(path, sha):
    return path.is_file() and digest(path) == sha


def fetch(path, sha, *urls):
    if valid(path, sha):
        return
    if os.environ.get('PORTRAIT_OFFLINE') == '1':
        raise RuntimeError(f"Missing or corrupt in offline mode: {path}")
    print(f"Downloading {path.name}", flush=True)
    tmp = path.with_suffix(path.suffix + '.part')
    for url in urls:
        rc = subprocess.call(['curl', '-q', '--proto', '=https', '--proto-redir', '=https',
                              '-fsSL', '--retry', '3', '--connect-timeout', '20',
                              '--max-time', '1800', '-o', str(tmp), url])
        if rc == 0 and valid(tmp, sha):
            tmp.replace(path)
            return
    raise RuntimeError(f"Cannot obtain SHA-256 verified file {path}")


def prepare():
    TOOLS.mkdir(exist_ok=True)
    (ROOT/'licenses').mkdir(exist_ok=True)
    if not (os.environ.get('PORTRAIT_BLENDER') or (TOOLS/'blender').is_file()):
        archive = TOOLS / (B + '.tar.xz')
        fetch(archive, '1109ac2261edee8d1074283ddefc6f150a7590e1d6c73ac00144ce64cc81ffad',
              f'https://download.blender.org/release/Blender4.5/{archive.name}')
        subprocess.run(['tar', '-xf', str(archive), '-C', str(TOOLS)], check=True)
        (TOOLS/'blender').unlink(missing_ok=True)
        (TOOLS/'blender').symlink_to(B + '/blender')
    for name, params in WEIGHTS.items():
        fetch(MODELS / name, *params)
    archive = CACHE / 'ict.zip'
    fetch(archive, '4977943e45e9e421c2b94fa8a0538eb9e4f9cc93123bc96bab753e5c26a6b27c',
          f'https://codeload.github.com/USC-ICT/ICT-FaceKit/zip/{ICT}')
    with zipfile.ZipFile(archive) as z:
        dest = MODELS / 'ict'
        dest.mkdir(exist_ok=True)
        for member in z.infolist():
            if member.is_dir():
                continue
            label = Path(member.filename)
            if label.parent.name == 'FaceXModel':
                target = dest / label.name
            elif label.name in {'LICENSE', 'CREDITS.md', 'README.md'} and len(label.parts) == 2:
                target = ROOT / 'licenses' / ('ICT-' + label.name)
            else:
                continue
            if target.is_file() and target.stat().st_size == member.file_size:
                continue
            with z.open(member) as source, open(target, 'wb') as out:
                shutil.copyfileobj(source, out)


if __name__ == '__main__':
    prepare()
