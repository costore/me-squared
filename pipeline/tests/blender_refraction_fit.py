"""Test Snell transport through two clear boundaries and a reflecting surface."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from mathutils import Vector
from scripts.trace_reflection import refract,reflect
normal=Vector((0.,0.,1.))
incoming=Vector((.56,-.127,-.82)).normalized()
ray=refract(incoming,normal,1./1.475)
assert ray.z<0. and abs(ray.x*1.475-incoming.x)<1e-6
assert (refract(ray,-normal,1.475)-incoming).length<1e-6
assert (refract(ray,normal,1.475)-incoming).length<1e-6
assert refract(Vector((.9,0,.1)).normalized(),normal,1.475) is None
r=reflect(incoming,normal)
assert (r-Vector((incoming.x,incoming.y,-incoming.z))).length<1.e-6
assert (reflect(r,-normal)-incoming).length<1.e-6
print('PASS lens entry, exit, total internal and corneal reflection')
