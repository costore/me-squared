"""Load the USC ICT scan PCA / expression basis without re-indexing OBJ seams.

All modeling, registration and baking computations operate in mm in a right
handed frame: X to the viewer's right, Y up, Z towards the front camera.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from .common import MODELS, read

SOURCE = MODELS / 'ict'
ARCHIVE = MODELS / 'face_basis.npz'
SKIN_END = 14034
SURFACE_END = 11144
FACE_END = 9230
COUNT_SKIN = 14062


def _positions(path):
    data = path.read_bytes().split(b'\nvt ',1)[0]
    block = data.split(b'\nv ',1)[1].replace(b'\nv ',b' ')
    pos = np.fromstring(block,sep=' ',dtype=np.float64).reshape(-1,3)*10.
    if pos.shape != (26719,3):
        raise ValueError(f"Invalid ICT vertices in {path}")
    return pos


def _build():
    name = SOURCE/'generic_neutral_mesh.obj'
    data = read(SOURCE/'vertex_indices.json')
    v = _positions(name)
    vt, faces, uv = [], [], []
    for line in name.read_text().splitlines():
        if line.startswith('vt '):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith('f '):
            parts = [s.split('/') for s in line.split()[1:]]
            if len(parts) == 3:
                parts.append(parts[-1])
            faces.append([int(q[0])-1 for q in parts])
            uv.append([int(q[1])-1 for q in parts])
    faces = np.array(faces,np.int32)
    assert faces.shape == (26384,4)
    uv = np.array(vt)[uv]
    def delta(key):
        return (_positions(SOURCE/(key+'.obj'))-v).astype('f')
    modes = np.stack([delta(f'identity{i:03}') for i in range(100)])
    names = data['expressions']
    shapes = np.stack([delta(n) for n in names])
    out = ARCHIVE.with_suffix('.part.npz')
    np.savez(out,v=v,faces=faces,uv=uv,land=np.array(data['idx_to_landmark_verts']),
             modes=modes, names=names, shapes=shapes)
    out.replace(ARCHIVE)


def triangulate(faces):
    ok = faces[:,2] != faces[:,3]
    return np.concatenate((faces[:, :3],faces[ok][:, [0,2,3]]),axis=0)


def loop_triangles(faces):
    ids = np.arange(faces.size).reshape(faces.shape)
    ids[faces[:,2] == faces[:,3],3] -= 1
    return triangulate(ids)


def atlas(uv):
    # Keep the head and its internal cavities in the same UV set, so the
    # export to GLB needs no support for UDIM. Preserve the original in Blend.
    uv = uv.copy()
    front = uv[...,0] < 1.
    uv[front] *= [.745,.995]
    uv[~front] = (uv[~front]-[1,0])*[.249,.617]+[.750,.025]
    return uv


def normals(v,triangles):
    tri = triangles
    vectors = np.cross(v[tri[:,1]]-v[tri[:,0]],v[tri[:,2]]-v[tri[:,0]])
    out = np.zeros_like(v)
    for i in range(3):
        np.add.at(out,tri[:,i],vectors)
    return out / np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)


@dataclass
class Model:
    v: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    land: np.ndarray
    modes: np.ndarray
    expr: dict

    def triangles(self,start=0,end=SKIN_END):
        return triangulate(self.faces[start:end])

    def reconstruct(self,weights):
        return self.v + np.einsum('i,ijk->jk',weights,self.modes[:len(weights)])

    def expression(self,keys,weights):
        return sum((w*self.expr[n] for n,w in zip(keys,weights)),np.zeros_like(self.v))


@lru_cache(maxsize=1)
def load():
    if not ARCHIVE.exists():
        _build()
    with np.load(ARCHIVE) as f:
        return Model(f['v'],f['faces'],f['uv'],f['land'],f['modes'],
                     dict(zip(f['names'],f['shapes'])))
